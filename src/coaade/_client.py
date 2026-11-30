"""The Coaade and AsyncCoaade clients: configuration, requests and retries."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Mapping, Optional, Union

import anyio
import httpx

from ._exceptions import APIConnectionError, APIError, APIStatusError, CoaadeError, _connection_error, _make_status_error, _parse_retry_after
from ._resources import AsyncChat, AsyncModels, Chat, Models
from ._version import __version__
from .types import APIObject

__all__ = ["Coaade", "AsyncCoaade", "DEFAULT_BASE_URL", "DEFAULT_TIMEOUT", "DEFAULT_MAX_RETRIES"]

DEFAULT_BASE_URL = "https://api.coaade.com/v1"
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 2

INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
# A Retry-After longer than this isn't waited out: the error is raised, with retry_after, for the caller to decide.
MAX_RETRY_AFTER = 60.0

USER_AGENT = f"coaade-python/{__version__}"


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


async def _async_sleep(seconds: float) -> None:
    await anyio.sleep(seconds)


def _json_default(value: object) -> Any:
    # Lets a response object, such as completion.choices[0].message, be sent back in messages.
    if isinstance(value, APIObject):
        return value.to_dict()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _should_retry(error: APIError) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code in (408, 409, 429) or error.status_code >= 500
    return False


class _BaseClient:
    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: Optional[str],
        timeout: Union[float, httpx.Timeout],
        max_retries: int,
        default_headers: Optional[Mapping[str, str]],
    ) -> None:
        if api_key is None:
            api_key = os.environ.get("COAADE_API_KEY")
        if not api_key:
            raise CoaadeError("No API key: pass api_key to the client or set the COAADE_API_KEY environment variable.")
        if base_url is None:
            base_url = os.environ.get("COAADE_BASE_URL") or DEFAULT_BASE_URL
        self.api_key = api_key
        self.base_url = str(base_url).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.default_headers = dict(default_headers or {})

    def _build_request(
        self, http: Union[httpx.Client, httpx.AsyncClient], method: str, path: str, body: Optional[Mapping[str, Any]], stream: bool
    ) -> httpx.Request:
        headers = httpx.Headers(
            {
                "Accept": "text/event-stream" if stream else "application/json",
                "User-Agent": USER_AGENT,
                "Authorization": f"Bearer {self.api_key}",
            }
        )
        content = None
        if body is not None:
            content = json.dumps(body, default=_json_default).encode("utf-8")
            headers["Content-Type"] = "application/json"
        headers.update(self.default_headers)
        return http.build_request(method, self.base_url + path, content=content, headers=headers)

    def _retry_delay(self, attempt: int, error: APIError) -> Optional[float]:
        """Seconds to wait before trying again after attempt number `attempt` (1 for the first) failed, or None to raise."""
        if attempt > self.max_retries or not _should_retry(error):
            return None
        if isinstance(error, APIStatusError):
            retry_after = _parse_retry_after(error.headers)
            if retry_after is not None:
                return retry_after if retry_after <= MAX_RETRY_AFTER else None
        delay = min(INITIAL_RETRY_DELAY * 2.0 ** (attempt - 1), MAX_RETRY_DELAY)
        return delay * (1 - 0.25 * random.random())


class Coaade(_BaseClient):
    """A client for the Coaade model API.

    Args:
        api_key: A ``coaade_sk_`` key with the Call models permission. Defaults to the ``COAADE_API_KEY`` environment
            variable.
        base_url: Defaults to the ``COAADE_BASE_URL`` environment variable, else ``https://api.coaade.com/v1``.
        timeout: Seconds to wait for the API (for a stream, between two events), or an ``httpx.Timeout``. Default 60.
        max_retries: How many times to retry a request that failed with a connection error, a timeout, 408, 409, 429
            or 5xx. Default 2.
        default_headers: Headers to send with every request.

    Use it in a ``with`` block, or call close(), to close its connections.
    """

    chat: Chat
    models: Models

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Union[float, httpx.Timeout] = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        default_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries, default_headers=default_headers)
        self._http = httpx.Client(timeout=timeout)
        self.chat = Chat(self)
        self.models = Models(self)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Coaade:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _request(self, method: str, path: str, *, body: Optional[Mapping[str, Any]] = None, stream: bool = False) -> httpx.Response:
        attempt = 0
        while True:
            attempt += 1
            request = self._build_request(self._http, method, path, body, stream)
            error: APIError
            try:
                response = self._http.send(request, stream=stream)
                if response.is_success:
                    return response
                if stream:
                    response.read()
                error = _make_status_error(response)
            except httpx.TransportError as err:
                error = _connection_error(err, request)
                error.__cause__ = err
            delay = self._retry_delay(attempt, error)
            if delay is None:
                raise error
            _sleep(delay)


class AsyncCoaade(_BaseClient):
    """An async client for the Coaade model API. It takes the same options as Coaade.

    Use it in an ``async with`` block, or call aclose(), to close its connections.
    """

    chat: AsyncChat
    models: AsyncModels

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Union[float, httpx.Timeout] = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        default_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries, default_headers=default_headers)
        self._http = httpx.AsyncClient(timeout=timeout)
        self.chat = AsyncChat(self)
        self.models = AsyncModels(self)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncCoaade:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, *, body: Optional[Mapping[str, Any]] = None, stream: bool = False) -> httpx.Response:
        attempt = 0
        while True:
            attempt += 1
            request = self._build_request(self._http, method, path, body, stream)
            error: APIError
            try:
                response = await self._http.send(request, stream=stream)
                if response.is_success:
                    return response
                if stream:
                    await response.aread()
                error = _make_status_error(response)
            except httpx.TransportError as err:
                error = _connection_error(err, request)
                error.__cause__ = err
            delay = self._retry_delay(attempt, error)
            if delay is None:
                raise error
            await _async_sleep(delay)
