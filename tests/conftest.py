from __future__ import annotations

from typing import AsyncIterator, Iterator, List

import pytest
from mock_server import TEST_KEY, MockAPI

import coaade._client
from coaade import AsyncCoaade, Coaade


@pytest.fixture(scope="session")
def mock_api() -> Iterator[MockAPI]:
    api = MockAPI()
    api.start()
    yield api
    api.stop()


@pytest.fixture(autouse=True)
def _clean(mock_api: MockAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_api.reset()
    monkeypatch.delenv("COAADE_API_KEY", raising=False)
    monkeypatch.delenv("COAADE_BASE_URL", raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def client(mock_api: MockAPI) -> Iterator[Coaade]:
    with Coaade(api_key=TEST_KEY, base_url=mock_api.base_url) as c:
        yield c


@pytest.fixture
async def async_client(mock_api: MockAPI) -> AsyncIterator[AsyncCoaade]:
    async with AsyncCoaade(api_key=TEST_KEY, base_url=mock_api.base_url) as c:
        yield c


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """The waits between retries, recorded instead of slept."""
    waits: List[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(coaade._client, "_sleep", waits.append)
    monkeypatch.setattr(coaade._client, "_async_sleep", record)
    return waits
