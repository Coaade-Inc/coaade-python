"""The API's endpoints: client.chat.completions and client.models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, Literal, Optional, Union, overload

from ._streaming import AsyncStream, Stream
from .types import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatModel,
    MessageParam,
    ModelList,
    ReasoningEffort,
    StreamOptionsParam,
    ToolChoiceParam,
    ToolParam,
)

if TYPE_CHECKING:
    from ._client import AsyncCoaade, Coaade

__all__ = ["Chat", "Completions", "Models", "AsyncChat", "AsyncCompletions", "AsyncModels"]

# A message to send: a dict, or an answer from an earlier response (completion.choices[0].message).
MessageInput = Union[MessageParam, ChatCompletionMessage]


def _chat_body(
    *,
    model: str,
    messages: Iterable[MessageInput],
    stream: Optional[bool],
    stream_options: Optional[StreamOptionsParam],
    temperature: Optional[float],
    max_tokens: Optional[int],
    max_completion_tokens: Optional[int],
    reasoning_effort: Optional[ReasoningEffort],
    tools: Optional[Iterable[ToolParam]],
    tool_choice: Optional[ToolChoiceParam],
    parallel_tool_calls: Optional[bool],
) -> Dict[str, Any]:
    body: Dict[str, Any] = {"model": model, "messages": list(messages)}
    optional: Dict[str, Any] = {
        "stream": stream,
        "stream_options": stream_options,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_completion_tokens": max_completion_tokens,
        "reasoning_effort": reasoning_effort,
        "tools": None if tools is None else list(tools),
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
    }
    body.update((key, value) for key, value in optional.items() if value is not None)
    return body


class Completions:
    def __init__(self, client: Coaade) -> None:
        self._client = client

    @overload
    def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Optional[Literal[False]] = None,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> ChatCompletion: ...

    @overload
    def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Literal[True],
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> Stream: ...

    @overload
    def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: bool,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> Union[ChatCompletion, Stream]: ...

    def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Optional[bool] = None,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> Union[ChatCompletion, Stream]:
        """Send a conversation and get the model's answer (POST /chat/completions).

        Args:
            model: ``"coaade-mind-1"`` or ``"coaade-code-2"``.
            messages: The conversation, in order, ending with a user message (or with tool results).
            stream: True to get a Stream of chunks as the answer is written.
            stream_options: ``{"include_usage": True}`` ends a stream with a chunk that carries the usage.
            temperature: Sampling temperature, 0 to 2.
            max_tokens: The most tokens the answer may have. An answer that reaches it ends with
                finish_reason ``"length"``.
            max_completion_tokens: The same cap; used instead of max_tokens when both are given.
            reasoning_effort: Coaade Mind's thinking: ``"off"``, ``"low"`` (the default) or ``"high"``.
            tools: Functions the model may call.
            tool_choice: ``"auto"``, ``"none"``, ``"required"``, or a named function.
            parallel_tool_calls: False asks for at most one tool call per answer.

        Arguments left as None aren't sent.
        """
        body = _chat_body(
            model=model,
            messages=messages,
            stream=stream,
            stream_options=stream_options,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
        if stream:
            return Stream(self._client._request("POST", "/chat/completions", body=body, stream=True))
        return ChatCompletion.from_dict(self._client._request("POST", "/chat/completions", body=body).json())


class Chat:
    def __init__(self, client: Coaade) -> None:
        self.completions = Completions(client)


class Models:
    def __init__(self, client: Coaade) -> None:
        self._client = client

    def list(self) -> ModelList:
        """The models your key can call (GET /models). The list depends on the key owner's plan."""
        return ModelList.from_dict(self._client._request("GET", "/models").json())


class AsyncCompletions:
    def __init__(self, client: AsyncCoaade) -> None:
        self._client = client

    @overload
    async def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Optional[Literal[False]] = None,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> ChatCompletion: ...

    @overload
    async def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Literal[True],
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> AsyncStream: ...

    @overload
    async def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: bool,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> Union[ChatCompletion, AsyncStream]: ...

    async def create(
        self,
        *,
        model: Union[str, ChatModel],
        messages: Iterable[MessageInput],
        stream: Optional[bool] = None,
        stream_options: Optional[StreamOptionsParam] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        tools: Optional[Iterable[ToolParam]] = None,
        tool_choice: Optional[ToolChoiceParam] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> Union[ChatCompletion, AsyncStream]:
        """Send a conversation and get the model's answer (POST /chat/completions). See Completions.create."""
        body = _chat_body(
            model=model,
            messages=messages,
            stream=stream,
            stream_options=stream_options,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
        if stream:
            return AsyncStream(await self._client._request("POST", "/chat/completions", body=body, stream=True))
        response = await self._client._request("POST", "/chat/completions", body=body)
        return ChatCompletion.from_dict(response.json())


class AsyncChat:
    def __init__(self, client: AsyncCoaade) -> None:
        self.completions = AsyncCompletions(client)


class AsyncModels:
    def __init__(self, client: AsyncCoaade) -> None:
        self._client = client

    async def list(self) -> ModelList:
        """The models your key can call (GET /models). The list depends on the key owner's plan."""
        response = await self._client._request("GET", "/models")
        return ModelList.from_dict(response.json())
