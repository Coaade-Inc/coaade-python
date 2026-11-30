"""Streamed completions: the API's Server-Sent Events, read as typed chunks."""

from __future__ import annotations

import codecs
import json
import re
from typing import Any, AsyncGenerator, AsyncIterator, Dict, Generator, Iterator, List, Optional

import httpx

from ._exceptions import APIError, _connection_error
from .types import (
    ChatCompletion,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionMessage,
    CompletionUsage,
    ToolCall,
    ToolCallFunction,
)

__all__ = ["Stream", "AsyncStream"]

_NEWLINE = re.compile(r"\r\n|\r|\n")


class _SSEDecoder:
    """Turns the bytes of a Server-Sent Events stream into each event's data. Comments (keep-alives) are skipped."""

    def __init__(self) -> None:
        self._text = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buffer = ""
        self._data: List[str] = []

    def feed(self, chunk: bytes) -> List[str]:
        return self._lines(self._text.decode(chunk), final=False)

    def flush(self) -> List[str]:
        return self._lines(self._text.decode(b"", final=True), final=True)

    def _lines(self, text: str, *, final: bool) -> List[str]:
        text = self._buffer + text
        held = ""
        if not final and text.endswith("\r"):
            # It may be the first half of a "\r\n" split across reads.
            held, text = "\r", text[:-1]
        lines = _NEWLINE.split(text)
        self._buffer = "" if final else lines.pop() + held
        events: List[str] = []
        for line in lines:
            if not line:
                if self._data:
                    events.append("\n".join(self._data))
                    self._data = []
            elif not line.startswith(":"):
                name, _, value = line.partition(":")
                if name == "data":
                    self._data.append(value[1:] if value.startswith(" ") else value)
        if final and self._data:
            events.append("\n".join(self._data))
            self._data = []
        return events


def _parse_chunk(data: str, response: httpx.Response) -> ChatCompletionChunk:
    payload = json.loads(data)
    if isinstance(payload, dict) and payload.get("error") is not None:
        # The request failed after the stream started: the API's last event is the error.
        raise APIError(
            "The stream ended with an error.",
            request=response.request,
            body=payload,
            request_id=response.headers.get("x-request-id"),
        )
    return ChatCompletionChunk.from_dict(payload)


class _Accumulator:
    """Joins a stream's chunks into one ChatCompletion."""

    def __init__(self) -> None:
        self._id = ""
        self._created = 0
        self._model = ""
        self._usage: Optional[CompletionUsage] = None
        self._choices: Dict[int, Dict[str, Any]] = {}

    def add(self, chunk: ChatCompletionChunk) -> None:
        self._id = self._id or chunk.id
        self._created = self._created or chunk.created
        self._model = self._model or chunk.model
        if chunk.usage is not None:
            self._usage = chunk.usage
        for choice in chunk.choices:
            acc = self._choices.setdefault(choice.index, _empty_choice())
            delta = choice.delta
            if delta.content is not None:
                acc["content"] = (acc["content"] or "") + delta.content
            for call in delta.tool_calls or []:
                tool = acc["tool_calls"].setdefault(call.index, {"id": "", "type": "function", "name": "", "arguments": ""})
                if call.id:
                    tool["id"] = call.id
                if call.type:
                    tool["type"] = call.type
                if call.function is not None:
                    tool["name"] += call.function.name or ""
                    tool["arguments"] += call.function.arguments or ""
            if choice.finish_reason is not None:
                acc["finish_reason"] = choice.finish_reason

    def completion(self) -> ChatCompletion:
        choices = []
        for index in sorted(self._choices) or [0]:
            acc = self._choices.get(index) or _empty_choice()
            calls = [
                ToolCall(id=t["id"], type=t["type"], function=ToolCallFunction(name=t["name"], arguments=t["arguments"]))
                for _, t in sorted(acc["tool_calls"].items())
            ]
            message = ChatCompletionMessage(role="assistant", content=acc["content"], tool_calls=calls or None)
            choices.append(ChatCompletionChoice(index=index, message=message, finish_reason=acc["finish_reason"]))
        return ChatCompletion(id=self._id, created=self._created, model=self._model, choices=choices, usage=self._usage)


def _empty_choice() -> Dict[str, Any]:
    return {"content": None, "tool_calls": {}, "finish_reason": None}


class Stream:
    """A streamed chat completion. Iterate it for ChatCompletionChunk objects as they arrive.

    Use it in a ``with`` block (or call close()) so the connection is freed if you stop early.
    get_final_completion() reads whatever is left and returns the whole answer as one ChatCompletion.
    """

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self._accumulator = _Accumulator()
        self._chunks = self._iter_chunks()

    def __iter__(self) -> Iterator[ChatCompletionChunk]:
        return self

    def __next__(self) -> ChatCompletionChunk:
        return next(self._chunks)

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop reading and close the connection."""
        self._chunks.close()
        self.response.close()

    def get_final_completion(self) -> ChatCompletion:
        """Read the rest of the stream and return the whole answer as one ChatCompletion.

        Its message joins the chunks' text and tool calls, with the last finish reason and, with
        ``stream_options={"include_usage": True}``, the usage. Chunks you already iterated over are included.
        """
        for _ in self:
            pass
        return self._accumulator.completion()

    def get_final_message(self) -> ChatCompletionMessage:
        """Read the rest of the stream and return the assistant's whole answer."""
        return self.get_final_completion().choices[0].message

    def _iter_chunks(self) -> Generator[ChatCompletionChunk, None, None]:
        decoder = _SSEDecoder()
        try:
            for raw in self.response.iter_bytes():
                for data in decoder.feed(raw):
                    if data == "[DONE]":
                        return
                    chunk = _parse_chunk(data, self.response)
                    self._accumulator.add(chunk)
                    yield chunk
            for data in decoder.flush():
                if data == "[DONE]":
                    return
                chunk = _parse_chunk(data, self.response)
                self._accumulator.add(chunk)
                yield chunk
        except httpx.TransportError as err:
            raise _connection_error(err, self.response.request) from err
        finally:
            self.response.close()


class AsyncStream:
    """A streamed chat completion for AsyncCoaade. Iterate it with ``async for``.

    Use it in an ``async with`` block (or call aclose()) so the connection is freed if you stop early.
    """

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self._accumulator = _Accumulator()
        self._chunks = self._iter_chunks()

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        return await self._chunks.__anext__()

    async def __aenter__(self) -> AsyncStream:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop reading and close the connection."""
        await self._chunks.aclose()
        await self.response.aclose()

    async def get_final_completion(self) -> ChatCompletion:
        """Read the rest of the stream and return the whole answer as one ChatCompletion (see Stream)."""
        async for _ in self:
            pass
        return self._accumulator.completion()

    async def get_final_message(self) -> ChatCompletionMessage:
        """Read the rest of the stream and return the assistant's whole answer."""
        return (await self.get_final_completion()).choices[0].message

    async def _iter_chunks(self) -> AsyncGenerator[ChatCompletionChunk, None]:
        decoder = _SSEDecoder()
        try:
            async for raw in self.response.aiter_bytes():
                for data in decoder.feed(raw):
                    if data == "[DONE]":
                        return
                    chunk = _parse_chunk(data, self.response)
                    self._accumulator.add(chunk)
                    yield chunk
            for data in decoder.flush():
                if data == "[DONE]":
                    return
                chunk = _parse_chunk(data, self.response)
                self._accumulator.add(chunk)
                yield chunk
        except httpx.TransportError as err:
            raise _connection_error(err, self.response.request) from err
        finally:
            await self.response.aclose()
