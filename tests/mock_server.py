"""A local stand-in for the Coaade model API, for the tests.

It answers like the API: bearer-key auth, GET /v1/models, and POST /v1/chat/completions as JSON or as Server-Sent
Events (with a keep-alive comment, and a usage chunk with include_usage). Errors use the API's
{"error": {message, type, code}} shape, and every response has an x-request-id.

With tools, it calls the first tool (or the one tool_choice names) with {"query": <the user's text>}. After a tool
message, it answers with the tool's result. Tests can queue scripted replies (error statuses, Retry-After, delays,
broken streams), which are sent first, in order.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Union

TEST_KEY = "coaade_sk_test_4f9c2a7e1b"
MODELS = ["coaade-mind-1", "coaade-code-2"]
CREATED = 1767225600
USAGE = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}

# A stream event: a dict is sent as a data event, a str is written as is, a number pauses that many seconds.
Event = Union[Dict[str, Any], str, float]


@dataclass
class Reply:
    status: int = 200
    body: Any = None
    headers: Dict[str, str] = field(default_factory=dict)
    events: Optional[List[Event]] = None
    delay: float = 0.0


@dataclass
class Recorded:
    method: str
    path: str
    headers: Dict[str, str]
    body: Any


def error_reply(status: int, type: str, code: str, message: str, headers: Optional[Dict[str, str]] = None) -> Reply:
    return Reply(status=status, body={"error": {"message": message, "type": type, "code": code}}, headers=headers or {})


def chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None, model: str = "coaade-mind-1") -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": CREATED,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


class MockAPI:
    def __init__(self) -> None:
        self.requests: List[Recorded] = []
        self._replies: List[Reply] = []
        self._lock = threading.Lock()
        self._count = 0
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()
            self._replies.clear()
            self._count = 0

    def enqueue(self, *replies: Reply) -> None:
        with self._lock:
            self._replies.extend(replies)

    def _take(self, recorded: Recorded) -> tuple:
        with self._lock:
            self.requests.append(recorded)
            self._count += 1
            return f"req_{self._count}", self._replies.pop(0) if self._replies else None

    def simulate(self, method: str, path: str, authorization: str, body: Any) -> Reply:
        if authorization != f"Bearer {TEST_KEY}":
            return error_reply(401, "authentication_error", "invalid_api_key", "Invalid API key.")
        if method == "GET" and path == "/v1/models":
            data = [{"id": m, "object": "model", "created": CREATED, "owned_by": "coaade"} for m in MODELS]
            return Reply(body={"object": "list", "data": data})
        if method == "POST" and path == "/v1/chat/completions":
            return _chat(body)
        return error_reply(404, "not_found_error", "not_found", "Not found.")


def _text(message: Dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content)
    return content or ""


def _chat(body: Any) -> Reply:
    model = body.get("model")
    if model not in MODELS:
        return error_reply(404, "not_found_error", "model_not_found", f'The model "{model}" does not exist.')
    messages = body.get("messages") or []
    if not messages:
        return error_reply(422, "invalid_request_error", "invalid_request", "messages must be a non-empty array.")
    last = messages[-1]
    tools = body.get("tools") or []
    tool_choice = body.get("tool_choice", "auto")
    call = None
    content: Optional[str]
    if last.get("role") == "tool":
        content = f"The tool returned: {_text(last)}"
    elif tools and tool_choice != "none":
        name = tool_choice["function"]["name"] if isinstance(tool_choice, dict) else tools[0]["function"]["name"]
        arguments = json.dumps({"query": _text(last)})
        call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
        content = None
    else:
        content = f"You said: {_text(last)}"
    finish_reason = "tool_calls" if call else "stop"

    if not body.get("stream"):
        message: Dict[str, Any] = {"role": "assistant", "content": content}
        if call:
            message["tool_calls"] = [call]
        choice = {"index": 0, "message": message, "finish_reason": finish_reason, "logprobs": None}
        completion = {"id": "chatcmpl-test", "object": "chat.completion", "created": CREATED, "model": model, "choices": [choice], "usage": USAGE}
        return Reply(body=completion)

    events: List[Event] = [chunk({"role": "assistant", "content": ""}, model=model), ": keep-alive\n\n"]
    if call:
        arguments = call["function"]["arguments"]
        half = len(arguments) // 2
        first = {"index": 0, "id": "call_1", "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}}
        events.append(chunk({"tool_calls": [first]}, model=model))
        events.append(chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[:half]}}]}, model=model))
        events.append(chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[half:]}}]}, model=model))
    else:
        for word in re.findall(r"\S+\s*", content or ""):
            events.append(chunk({"content": word}, model=model))
    events.append(chunk({}, finish_reason, model=model))
    if (body.get("stream_options") or {}).get("include_usage"):
        events.append({**chunk({}, model=model), "choices": [], "usage": USAGE})
    events.append("data: [DONE]\n\n")
    return Reply(events=events)


def _handler(api: MockAPI) -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            headers = {name.lower(): value for name, value in self.headers.items()}
            request_id, reply = api._take(Recorded(self.command, self.path, headers, body))
            if reply is None:
                reply = api.simulate(self.command, self.path, headers.get("authorization", ""), body)
            try:
                if reply.delay:
                    time.sleep(reply.delay)
                self._send(reply, request_id)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _send(self, reply: Reply, request_id: str) -> None:
            self.send_response(reply.status)
            self.send_header("x-request-id", request_id)
            for name, value in reply.headers.items():
                self.send_header(name, value)
            if reply.events is None:
                if isinstance(reply.body, str):
                    data, kind = reply.body.encode(), "text/html"
                else:
                    data, kind = (b"" if reply.body is None else json.dumps(reply.body).encode()), "application/json"
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in reply.events:
                if isinstance(event, (int, float)):
                    time.sleep(event)
                    continue
                data = (event if isinstance(event, str) else f"data: {json.dumps(event)}\n\n").encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    return Handler
