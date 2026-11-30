from __future__ import annotations

from mock_server import MockAPI

from coaade import Coaade
from coaade.types import ChatCompletion, ChatCompletionMessage, CompletionUsage, Model, ModelList


def test_create_returns_a_typed_completion(client: Coaade) -> None:
    completion = client.chat.completions.create(
        model="coaade-mind-1",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ],
    )
    assert isinstance(completion, ChatCompletion)
    assert completion.object == "chat.completion"
    assert completion.model == "coaade-mind-1"
    choice = completion.choices[0]
    assert isinstance(choice.message, ChatCompletionMessage)
    assert choice.message.role == "assistant"
    assert choice.message.content == "You said: Hello"
    assert choice.message.tool_calls is None
    assert choice.finish_reason == "stop"
    assert completion.usage == CompletionUsage(prompt_tokens=12, completion_tokens=5, total_tokens=17)


def test_create_sends_the_given_parameters_only(client: Coaade, mock_api: MockAPI) -> None:
    client.chat.completions.create(
        model="coaade-code-2",
        messages=[{"role": "developer", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        temperature=0.2,
        max_tokens=100,
        max_completion_tokens=50,
        reasoning_effort="high",
    )
    sent = mock_api.requests[0]
    assert sent.method == "POST"
    assert sent.path == "/v1/chat/completions"
    assert sent.headers["accept"] == "application/json"
    assert sent.body == {
        "model": "coaade-code-2",
        "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        "temperature": 0.2,
        "max_tokens": 100,
        "max_completion_tokens": 50,
        "reasoning_effort": "high",
    }


def test_a_minimal_request_has_just_the_model_and_messages(client: Coaade, mock_api: MockAPI) -> None:
    client.chat.completions.create(model="coaade-mind-1", messages=[{"role": "user", "content": "Hi"}])
    assert mock_api.requests[0].body == {"model": "coaade-mind-1", "messages": [{"role": "user", "content": "Hi"}]}


def test_models_list(client: Coaade, mock_api: MockAPI) -> None:
    models = client.models.list()
    assert isinstance(models, ModelList)
    assert models.object == "list"
    assert models.data[0] == Model(id="coaade-mind-1", created=1767225600, owned_by="coaade", object="model")
    assert mock_api.requests[0].method == "GET"
    assert mock_api.requests[0].path == "/v1/models"
    assert mock_api.requests[0].body is None


def test_response_objects_ignore_unknown_fields_and_convert_back() -> None:
    completion = ChatCompletion.from_dict(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "coaade-mind-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi", "extra": 1}, "finish_reason": "stop"}],
            "added_later": True,
        }
    )
    assert completion.choices[0].message.content == "Hi"
    assert completion.choices[0].message.to_dict() == {"role": "assistant", "content": "Hi"}
