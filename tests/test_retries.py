from __future__ import annotations

import socket
from typing import List

import httpx
import pytest
from mock_server import TEST_KEY, MockAPI, Reply, error_reply

import coaade._client
from coaade import APIConnectionError, Coaade, InternalServerError, RateLimitError
from coaade._exceptions import _make_status_error

HI = [{"role": "user", "content": "Hi"}]


def busy(status: int = 503, **headers: str) -> Reply:
    return error_reply(status, "server_error", "service_unavailable", "Try again.", headers)


def test_retries_then_succeeds(client: Coaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(busy(503), busy(500))
    completion = client.chat.completions.create(model="coaade-mind-1", messages=HI)
    assert completion.choices[0].message.content == "You said: Hi"
    assert len(mock_api.requests) == 3
    assert mock_api.requests[0].body == mock_api.requests[2].body
    assert len(sleeps) == 2
    assert 0.375 <= sleeps[0] <= 0.5
    assert 0.75 <= sleeps[1] <= 1.0


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504])
def test_retryable_statuses_are_retried(client: Coaade, mock_api: MockAPI, sleeps: List[float], status: int) -> None:
    mock_api.enqueue(busy(status))
    client.models.list()
    assert len(mock_api.requests) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_other_client_errors_are_not_retried(client: Coaade, mock_api: MockAPI, sleeps: List[float], status: int) -> None:
    mock_api.enqueue(error_reply(status, "invalid_request_error", "nope", "No."))
    with pytest.raises(coaade.APIStatusError):
        client.models.list()
    assert len(mock_api.requests) == 1
    assert sleeps == []


def test_the_last_error_is_raised_when_retries_run_out(client: Coaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(busy(), busy(), busy(), busy())
    with pytest.raises(InternalServerError):
        client.models.list()
    assert len(mock_api.requests) == 3
    assert len(sleeps) == 2


def test_max_retries_zero_sends_once(mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(busy())
    with Coaade(api_key=TEST_KEY, base_url=mock_api.base_url, max_retries=0) as client:
        with pytest.raises(InternalServerError):
            client.models.list()
    assert len(mock_api.requests) == 1


def test_retry_after_is_honored(client: Coaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(error_reply(429, "rate_limit_error", "model_busy", "Busy.", {"Retry-After": "5"}))
    client.models.list()
    assert sleeps == [5.0]


def test_a_retry_after_over_a_minute_is_raised_at_once(client: Coaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(error_reply(429, "rate_limit_error", "rate_limit_exceeded", "Slow down.", {"Retry-After": "120"}))
    with pytest.raises(RateLimitError) as caught:
        client.models.list()
    assert caught.value.retry_after == 120.0
    assert len(mock_api.requests) == 1
    assert sleeps == []


def test_connection_errors_are_retried(sleeps: List[float]) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with Coaade(api_key=TEST_KEY, base_url=f"http://127.0.0.1:{port}/v1") as client:
        with pytest.raises(APIConnectionError):
            client.models.list()
    assert len(sleeps) == 2


def test_timeouts_are_retried(mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(Reply(delay=1.0, body={}))
    with Coaade(api_key=TEST_KEY, base_url=mock_api.base_url, timeout=0.3) as client:
        assert len(client.models.list().data) == 2
    assert len(sleeps) == 1


def test_a_stream_is_retried_until_it_starts(client: Coaade, mock_api: MockAPI, sleeps: List[float]) -> None:
    mock_api.enqueue(busy(502))
    stream = client.chat.completions.create(model="coaade-mind-1", messages=HI, stream=True)
    assert stream.get_final_message().content == "You said: Hi"
    assert len(mock_api.requests) == 2


def test_backoff_doubles_with_jitter_up_to_a_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Coaade(api_key=TEST_KEY, max_retries=10)
    error = _make_status_error(httpx.Response(500, request=httpx.Request("GET", "https://api.coaade.com/v1/models")))
    monkeypatch.setattr(coaade._client.random, "random", lambda: 0.0)
    assert [client._retry_delay(n, error) for n in (1, 2, 3, 4, 5, 6)] == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]
    monkeypatch.setattr(coaade._client.random, "random", lambda: 1.0)
    assert [client._retry_delay(n, error) for n in (1, 2, 3)] == [0.375, 0.75, 1.5]
    assert client._retry_delay(11, error) is None
