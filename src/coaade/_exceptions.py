"""The errors the SDK raises. Every one is a CoaadeError; every error about a request is an APIError."""

from __future__ import annotations

import email.utils
import math
import time
from typing import Any, Mapping, Optional, Type

import httpx

__all__ = [
    "CoaadeError",
    "APIError",
    "APIStatusError",
    "BadRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "RateLimitError",
    "InternalServerError",
    "APIConnectionError",
    "APITimeoutError",
]


class CoaadeError(Exception):
    """The base of every error the SDK raises."""


class APIError(CoaadeError):
    """A request failed: the API answered with an error, or it could not be reached.

    Attributes:
        message: The API's human-readable message, or the SDK's own when the API sent none.
        status_code: The HTTP status, or None when there is none (a connection error, or an error inside a stream).
        type: The error's type, such as ``"rate_limit_error"``.
        code: The machine-readable code, such as ``"model_busy"``. Branch on this, not on the message.
        param: The request field the error is about, when the API names one.
        request_id: The response's ``x-request-id`` header. Quote it if you contact support.
        body: The error body: the parsed JSON, or the text when it isn't JSON.
    """

    def __init__(
        self,
        message: str,
        *,
        request: Optional[httpx.Request] = None,
        body: object = None,
        status_code: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> None:
        error = body.get("error") if isinstance(body, Mapping) else None
        if not isinstance(error, Mapping):
            error = {}
        api_message = error.get("message")
        self.message: str = api_message if isinstance(api_message, str) and api_message else message
        self.status_code: Optional[int] = status_code
        self.type: Optional[str] = _str_or_none(error.get("type"))
        self.code: Optional[str] = _str_or_none(error.get("code"))
        self.param: Optional[str] = _str_or_none(error.get("param"))
        self.request_id: Optional[str] = request_id
        self.body: object = body
        self.request: Optional[httpx.Request] = request
        prefix = " ".join(str(part) for part in (status_code, self.code) if part)
        super().__init__(f"{prefix}: {self.message}" if prefix else self.message)


class APIStatusError(APIError):
    """The API answered with an error status (4xx or 5xx). ``headers`` holds the response headers."""

    status_code: int

    def __init__(self, message: str, *, response: httpx.Response, body: object) -> None:
        self.response = response
        self.headers: httpx.Headers = response.headers
        super().__init__(
            message,
            request=response.request,
            body=body,
            status_code=response.status_code,
            request_id=response.headers.get("x-request-id"),
        )


class BadRequestError(APIStatusError):
    """400 or 422: the request is invalid. ``code`` says why, such as ``"invalid_request"``."""


class AuthenticationError(APIStatusError):
    """401: the API key is missing, malformed or unknown."""


class PermissionDeniedError(APIStatusError):
    """403: the key may not do this, such as a key without model access or a model its plan doesn't include."""


class NotFoundError(APIStatusError):
    """404: there is no such model or path."""


class RateLimitError(APIStatusError):
    """429: a rate or fair-use limit was hit, or the model is busy.

    Attributes:
        retry_after: Seconds to wait before trying again, from the Retry-After header, or None without one.
            Any ``x-ratelimit-*`` headers are in ``headers``.
    """

    def __init__(self, message: str, *, response: httpx.Response, body: object) -> None:
        super().__init__(message, response=response, body=body)
        self.retry_after: Optional[float] = _parse_retry_after(response.headers)


class InternalServerError(APIStatusError):
    """5xx: the API or the model failed."""


class APIConnectionError(APIError):
    """The API could not be reached, or the connection broke."""

    def __init__(self, *, request: Optional[httpx.Request] = None, message: str = "Could not connect to the Coaade API.") -> None:
        super().__init__(message, request=request)


class APITimeoutError(APIConnectionError):
    """The API took longer than the client's timeout to answer."""

    def __init__(self, *, request: Optional[httpx.Request] = None) -> None:
        super().__init__(request=request, message="The request to the Coaade API timed out.")


def _str_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _status_error_class(status: int) -> Type[APIStatusError]:
    if status in (400, 422):
        return BadRequestError
    if status == 401:
        return AuthenticationError
    if status == 403:
        return PermissionDeniedError
    if status == 404:
        return NotFoundError
    if status == 429:
        return RateLimitError
    if status >= 500:
        return InternalServerError
    return APIStatusError


def _make_status_error(response: httpx.Response) -> APIStatusError:
    """The error for a response with an error status. Its body must have been read."""
    body: object
    try:
        body = response.json()
    except ValueError:
        body = response.text or None
    fallback = f"HTTP {response.status_code} {response.reason_phrase}".strip()
    return _status_error_class(response.status_code)(fallback, response=response, body=body)


def _connection_error(err: httpx.TransportError, request: Optional[httpx.Request]) -> APIConnectionError:
    if isinstance(err, httpx.TimeoutException):
        return APITimeoutError(request=request)
    return APIConnectionError(request=request)


def _parse_retry_after(headers: Optional[Mapping[str, str]]) -> Optional[float]:
    """Seconds to wait, from a Retry-After header (a number of seconds or an HTTP date), or None."""
    value = headers.get("retry-after") if headers is not None else None
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        seconds = when.timestamp() - time.time()
    if not math.isfinite(seconds):
        return None
    return max(seconds, 0.0)
