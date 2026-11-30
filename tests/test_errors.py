from __future__ import annotations

import socket
import time
from email.utils import formatdate
from typing import Type

import pytest
from mock_server import TEST_KEY, MockAPI, Reply, error_reply

from coaade import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Coaade,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from coaade._exceptions import _parse_retry_after

HI = [{"role": "user", "content": "Hi"}]


@pytest.fixture
def once(mock_api: MockAPI) -> Coaade:
    return Coaade(api_key=TEST_KEY, base_url=mock_api.base_url, max_retries=0)


@pytest.mark.parametrize(
    ("status", "error_class", "error_type", "code"),
    [
        (400, BadRequestError, "invalid_request_error", "unsupported_content"),
        (422, BadRequestError, "invalid_request_error", "invalid_request"),
        (401, AuthenticationError, "authentication_error", "invalid_api_key"),
        (403, PermissionDeniedError, "permission_error", "model_not_in_plan"),
        (404, NotFoundError, "not_found_error", "model_not_found"),
        (429, RateLimitError, "rate_limit_error", "rate_limit_exceeded"),
        (500, InternalServerError, "server_error", "internal_error"),
        (502, InternalServerError, "server_error", "model_error"),
        (503, InternalServerError, "server_error", "service_unavailable"),
        (504, InternalServerError, "server_error", "model_timeout"),
        (413, APIStatusError, "invalid_request_error", "context_length_exceeded"),
    ],
)
def test_each_status_raises_its_error_class(
    once: Coaade, mock_api: MockAPI, status: int, error_class: Type[APIStatusError], error_type: str, code: str
) -> None:
    mock_api.enqueue(error_reply(status, error_type, code, "Something about the request."))
    with pytest.raises(error_class) as caught:
        once.chat.completions.create(model="coaade-mind-1", messages=HI)
    err = caught.value
    assert type(err) is error_class
    assert isinstance(err, APIError)
    assert err.status_code == status
    assert err.type == error_type
    assert err.code == code
    assert err.message == "Something about the request."
    assert err.request_id == "req_1"
    assert err.headers["x-request-id"] == "req_1"
    assert str(err) == f"{status} {code}: Something about the request."


def test_param_is_read_when_the_api_sends_it(once: Coaade, mock_api: MockAPI) -> None:
    body = {"error": {"message": "temperature must be a number between 0 and 2.", "type": "invalid_request_error", "code": "invalid_request", "param": "temperature"}}
    mock_api.enqueue(Reply(status=422, body=body))
    with pytest.raises(BadRequestError) as caught:
        once.chat.completions.create(model="coaade-mind-1", messages=HI, temperature=3)
    assert caught.value.param == "temperature"


def test_a_rate_limit_error_carries_retry_after_and_the_rate_limit_headers(once: Coaade, mock_api: MockAPI) -> None:
    headers = {"Retry-After": "7", "x-ratelimit-limit": "60", "x-ratelimit-remaining": "0", "x-ratelimit-reset": "7"}
    mock_api.enqueue(error_reply(429, "rate_limit_error", "model_busy", "Coaade Mind is busy right now.", headers))
    with pytest.raises(RateLimitError) as caught:
        once.chat.completions.create(model="coaade-mind-1", messages=HI)
    assert caught.value.retry_after == 7.0
    assert caught.value.headers["x-ratelimit-remaining"] == "0"
    assert caught.value.code == "model_busy"


def test_retry_after_may_be_seconds_or_a_date() -> None:
    assert _parse_retry_after({"retry-after": "2.5"}) == 2.5
    assert _parse_retry_after({"retry-after": "-3"}) == 0.0
    assert _parse_retry_after({"retry-after": "soon"}) is None
    assert _parse_retry_after({}) is None
    in_ten = _parse_retry_after({"retry-after": formatdate(time.time() + 10, usegmt=True)})
    assert in_ten is not None and 8 <= in_ten <= 10


def test_a_body_that_is_not_json_still_raises(once: Coaade, mock_api: MockAPI) -> None:
    mock_api.enqueue(Reply(status=502, body="<html>Bad gateway</html>"))
    with pytest.raises(InternalServerError) as caught:
        once.chat.completions.create(model="coaade-mind-1", messages=HI)
    assert caught.value.message == "HTTP 502 Bad Gateway"
    assert caught.value.code is None
    assert caught.value.body == "<html>Bad gateway</html>"


def test_the_mock_api_answers_unknown_models_with_not_found(once: Coaade) -> None:
    with pytest.raises(NotFoundError) as caught:
        once.chat.completions.create(model="no-such-model", messages=HI)
    assert caught.value.code == "model_not_found"


def test_an_unreachable_api_is_a_connection_error() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = Coaade(api_key=TEST_KEY, base_url=f"http://127.0.0.1:{port}/v1", max_retries=0)
    with pytest.raises(APIConnectionError) as caught:
        client.models.list()
    assert type(caught.value) is APIConnectionError
    assert caught.value.status_code is None
    assert caught.value.__cause__ is not None


def test_a_slow_answer_is_a_timeout_error(mock_api: MockAPI) -> None:
    mock_api.enqueue(Reply(delay=1.0, body={}))
    client = Coaade(api_key=TEST_KEY, base_url=mock_api.base_url, timeout=0.3, max_retries=0)
    with pytest.raises(APITimeoutError) as caught:
        client.models.list()
    assert isinstance(caught.value, APIConnectionError)
