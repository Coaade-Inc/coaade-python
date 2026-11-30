from __future__ import annotations

import json
from typing import List

import pytest
from mock_server import TEST_KEY, MockAPI, Reply, chunk, error_reply

from coaade import APIError, APITimeoutError, AsyncCoaade, AsyncStream, PermissionDeniedError, RateLimitError
from coaade.types import ChatCompletion, ChatCompletionChunk

pytestmark = pytest.mark.anyio

HI = [{"role": "user", "content": "Hi there"}]
WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}


async def test_create(async_client: AsyncCoaade, mock_api: MockAPI) -> None:
    completion = await async_client.chat.completions.create(model="coaade-mind-1", messages=HI, reasoning_effort="off")
    assert isinstance(completion, ChatCompletion)
    assert completion.choices[0].message.content == "You said: Hi there"
    assert mock_api.requests[0].body["reasoning_effort"] == "off"


async def test_models_list(async_client: AsyncCoaade) -> None:
    models = await async_client.models.list()
    assert [m.id for m in models.data] == ["coaade-mind-1", "coaade-code-2"]


async def test_stream(async_client: AsyncCoaade) -> None:
    stream = await async_client.chat.completions.create(model="coaade-mind-1", messages=HI, stream=True)
    assert isinstance(stream, AsyncStream)
    async with stream:
        chunks = [c async for c in stream]
    assert all(isinstance(c, ChatCompletionChunk) for c in chunks)
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "You said: Hi there"


async def test_get_final_completion(async_client: AsyncCoaade) -> None:
    stream = await async_client.chat.completions.create(
        model="coaade-mind-1", messages=HI, stream=True, stream_options={"include_usage": True}
    )
    completion = await stream.get_final_completion()
    assert completion.choices[0].message.content == "You said: Hi there"
    assert completion.usage is not None and completion.usage.total_tokens == 17


async def test_streamed_tool_calls(async_client: AsyncCoaade) -> None:
    stream = await async_client.chat.completions.create(model="coaade-mind-1", messages=HI, tools=[WEATHER], stream=True)
    message = await stream.get_final_message()
    assert message.tool_calls is not None
    assert message.tool_calls[0].function.name == "get_weather"
    assert json.loads(message.tool_calls[0].function.arguments) == {"query": "Hi there"}


async def test_an_error_inside_the_stream_is_raised(async_client: AsyncCoaade, mock_api: MockAPI) -> None:
    error = {"error": {"message": "The model took too long to respond.", "type": "server_error", "code": "model_timeout"}}
    mock_api.enqueue(Reply(events=[chunk({"role": "assistant", "content": ""}), error, "data: [DONE]\n\n"]))
    stream = await async_client.chat.completions.create(model="coaade-mind-1", messages=HI, stream=True)
    with pytest.raises(APIError) as caught:
        await stream.get_final_completion()
    assert caught.value.code == "model_timeout"


async def test_errors(async_client: AsyncCoaade, mock_api: MockAPI) -> None:
    mock_api.enqueue(error_reply(403, "permission_error", "model_access_disabled", "This API key can't call models."))
    with pytest.raises(PermissionDeniedError) as caught:
        await async_client.models.list()
    assert caught.value.status_code == 403
    assert caught.value.code == "model_access_disabled"
    assert caught.value.request_id == "req_1"


async def test_retries(async_client: AsyncCoaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(error_reply(429, "rate_limit_error", "model_busy", "Busy.", {"Retry-After": "1"}), error_reply(503, "server_error", "service_unavailable", "Later."))
    completion = await async_client.chat.completions.create(model="coaade-mind-1", messages=HI)
    assert completion.choices[0].finish_reason == "stop"
    assert len(mock_api.requests) == 3
    assert sleeps[0] == 1.0
    assert 0.75 <= sleeps[1] <= 1.0


async def test_retries_run_out(mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(*[error_reply(429, "rate_limit_error", "rate_limit_exceeded", "Slow down.", {"Retry-After": "2"})] * 2)
    async with AsyncCoaade(api_key=TEST_KEY, base_url=mock_api.base_url, max_retries=1) as client:
        with pytest.raises(RateLimitError) as caught:
            await client.models.list()
    assert caught.value.retry_after == 2.0
    assert sleeps == [2.0]


async def test_timeout(mock_api: MockAPI) -> None:
    mock_api.enqueue(Reply(delay=1.0, body={}))
    async with AsyncCoaade(api_key=TEST_KEY, base_url=mock_api.base_url, timeout=0.3, max_retries=0) as client:
        with pytest.raises(APITimeoutError):
            await client.models.list()
