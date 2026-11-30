from __future__ import annotations

import pytest
from mock_server import TEST_KEY, MockAPI, Reply, chunk

from coaade import APIError, APITimeoutError, AuthenticationError, Coaade, Stream
from coaade._streaming import _SSEDecoder
from coaade.types import ChatCompletion, ChatCompletionChunk, CompletionUsage

HELLO = [{"role": "user", "content": "Count to three please"}]


def test_a_stream_yields_typed_chunks(client: Coaade, mock_api: MockAPI) -> None:
    with client.chat.completions.create(model="coaade-mind-1", messages=HELLO, stream=True) as stream:
        assert isinstance(stream, Stream)
        chunks = list(stream)
    assert all(isinstance(c, ChatCompletionChunk) for c in chunks)
    assert chunks[0].choices[0].delta.role == "assistant"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "You said: Count to three please"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert mock_api.requests[0].body["stream"] is True
    assert mock_api.requests[0].headers["accept"] == "text/event-stream"


def test_get_final_completion_joins_the_chunks(client: Coaade, mock_api: MockAPI) -> None:
    stream = client.chat.completions.create(
        model="coaade-mind-1", messages=HELLO, stream=True, stream_options={"include_usage": True}
    )
    completion = stream.get_final_completion()
    assert isinstance(completion, ChatCompletion)
    assert completion.id == "chatcmpl-test"
    assert completion.model == "coaade-mind-1"
    assert completion.choices[0].message.content == "You said: Count to three please"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage == CompletionUsage(prompt_tokens=12, completion_tokens=5, total_tokens=17)
    assert mock_api.requests[0].body["stream_options"] == {"include_usage": True}
    assert stream.response.is_closed


def test_get_final_message_includes_chunks_already_read(client: Coaade) -> None:
    with client.chat.completions.create(model="coaade-mind-1", messages=HELLO, stream=True) as stream:
        first = next(stream)
        second = next(stream)
        message = stream.get_final_message()
    assert first.choices[0].delta.content == ""
    assert second.choices[0].delta.content == "You "
    assert message.role == "assistant"
    assert message.content == "You said: Count to three please"


def test_an_error_inside_the_stream_is_raised(client: Coaade, mock_api: MockAPI) -> None:
    error = {"error": {"message": "The model request failed. Please try again.", "type": "server_error", "code": "model_error"}}
    mock_api.enqueue(Reply(events=[chunk({"role": "assistant", "content": ""}), chunk({"content": "Par"}), error, "data: [DONE]\n\n"]))
    stream = client.chat.completions.create(model="coaade-mind-1", messages=HELLO, stream=True)
    seen = []
    with pytest.raises(APIError) as caught:
        for c in stream:
            seen.append(c.choices[0].delta.content)
    assert seen == ["", "Par"]
    assert caught.value.status_code is None
    assert caught.value.code == "model_error"
    assert caught.value.type == "server_error"
    assert caught.value.message == "The model request failed. Please try again."
    assert caught.value.request_id == "req_1"


def test_the_timeout_applies_between_events(mock_api: MockAPI) -> None:
    mock_api.enqueue(Reply(events=[chunk({"role": "assistant", "content": ""}), 1.0, "data: [DONE]\n\n"]))
    with Coaade(api_key=TEST_KEY, base_url=mock_api.base_url, timeout=0.3, max_retries=0) as client:
        stream = client.chat.completions.create(model="coaade-mind-1", messages=HELLO, stream=True)
        with pytest.raises(APITimeoutError):
            list(stream)


def test_an_error_status_is_raised_before_the_stream_starts(mock_api: MockAPI) -> None:
    with Coaade(api_key="coaade_sk_wrong", base_url=mock_api.base_url) as client:
        with pytest.raises(AuthenticationError) as caught:
            client.chat.completions.create(model="coaade-mind-1", messages=HELLO, stream=True)
    assert caught.value.code == "invalid_api_key"
    assert len(mock_api.requests) == 1


def test_the_decoder_handles_split_reads_comments_and_line_endings() -> None:
    decoder = _SSEDecoder()
    events = []
    for part in [b'data: {"a"', b": 1}\r", b"\n\r\n: keep-alive\n\n", b"data: line one\ndata: line two\n", b"\n", b"data: [DONE]"]:
        events += decoder.feed(part)
    events += decoder.flush()
    assert events == ['{"a": 1}', "line one\nline two", "[DONE]"]


def test_the_decoder_joins_multibyte_characters_split_across_reads() -> None:
    decoder = _SSEDecoder()
    data = "data: caf\u00e9\n\n".encode()
    assert decoder.feed(data[:10]) + decoder.feed(data[10:]) == ["caf\u00e9"]
