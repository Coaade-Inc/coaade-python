from __future__ import annotations

import pytest
from mock_server import TEST_KEY, MockAPI

import coaade
from coaade import AsyncCoaade, Coaade, CoaadeError


def test_reads_the_key_and_base_url_from_the_environment(mock_api: MockAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COAADE_API_KEY", TEST_KEY)
    monkeypatch.setenv("COAADE_BASE_URL", mock_api.base_url)
    with Coaade() as client:
        assert [m.id for m in client.models.list().data] == ["coaade-mind-1", "coaade-code-2"]
    assert mock_api.requests[0].headers["authorization"] == f"Bearer {TEST_KEY}"


def test_defaults_to_the_coaade_api() -> None:
    client = Coaade(api_key="coaade_sk_example")
    assert client.base_url == "https://api.coaade.com/v1"
    assert client.max_retries == 2
    assert client.timeout == 60.0
    assert AsyncCoaade(api_key="coaade_sk_example").base_url == "https://api.coaade.com/v1"


def test_a_missing_key_is_an_error() -> None:
    with pytest.raises(CoaadeError, match="COAADE_API_KEY"):
        Coaade()
    with pytest.raises(CoaadeError, match="COAADE_API_KEY"):
        AsyncCoaade()


def test_sends_its_user_agent_and_custom_headers(mock_api: MockAPI) -> None:
    headers = {"X-Team": "search", "accept": "application/json"}
    with Coaade(api_key=TEST_KEY, base_url=mock_api.base_url + "/", default_headers=headers) as client:
        client.chat.completions.create(model="coaade-mind-1", messages=[{"role": "user", "content": "Hi"}])
    sent = mock_api.requests[0]
    assert sent.path == "/v1/chat/completions"
    assert sent.headers["user-agent"] == f"coaade-python/{coaade.__version__}"
    assert sent.headers["x-team"] == "search"
    assert sent.headers["content-type"] == "application/json"


def test_never_shows_the_key(mock_api: MockAPI) -> None:
    secret = "coaade_sk_live_do_not_print_me"
    client = Coaade(api_key=secret, base_url=mock_api.base_url, max_retries=0)
    with pytest.raises(coaade.AuthenticationError) as caught:
        client.models.list()
    assert secret not in repr(client)
    assert secret not in str(caught.value)
    assert secret not in repr(caught.value)
    assert secret not in repr(caught.value.request.headers)
