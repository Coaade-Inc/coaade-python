from __future__ import annotations

import json
from typing import List

from mock_server import MockAPI

from coaade import Coaade
from coaade.types import MessageParam, ToolCall, ToolCallFunction, ToolParam

WEATHER: ToolParam = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}
CLOCK: ToolParam = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}


def test_tools_and_tool_choice_are_sent(client: Coaade, mock_api: MockAPI) -> None:
    client.chat.completions.create(
        model="coaade-mind-1",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[WEATHER, CLOCK],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    body = mock_api.requests[0].body
    assert body["tools"] == [WEATHER, CLOCK]
    assert body["tool_choice"] == "required"
    assert body["parallel_tool_calls"] is False


def test_tool_calls_in_a_response_are_typed(client: Coaade) -> None:
    completion = client.chat.completions.create(
        model="coaade-mind-1",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[WEATHER, CLOCK],
        tool_choice={"type": "function", "function": {"name": "get_time"}},
    )
    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert choice.message.tool_calls == [
        ToolCall(id="call_1", type="function", function=ToolCallFunction(name="get_time", arguments='{"query": "Weather in Paris?"}'))
    ]


def test_streamed_tool_call_deltas_are_joined(client: Coaade) -> None:
    stream = client.chat.completions.create(
        model="coaade-mind-1", messages=[{"role": "user", "content": "Weather in Paris?"}], tools=[WEATHER], stream=True
    )
    chunks = list(stream)
    deltas = [d for c in chunks for d in (c.choices[0].delta.tool_calls or [])]
    assert deltas[0].id == "call_1"
    assert deltas[0].function is not None and deltas[0].function.name == "get_weather"
    assert len(deltas) == 3

    completion = stream.get_final_completion()
    assert completion.choices[0].finish_reason == "tool_calls"
    call = completion.choices[0].message.tool_calls[0]  # type: ignore[index]
    assert (call.id, call.type, call.function.name) == ("call_1", "function", "get_weather")
    assert json.loads(call.function.arguments) == {"query": "Weather in Paris?"}


def test_a_tool_loop_sends_the_call_and_its_result_back(client: Coaade, mock_api: MockAPI) -> None:
    messages: List[MessageParam] = [{"role": "user", "content": "Weather in Paris?"}]
    first = client.chat.completions.create(model="coaade-mind-1", messages=messages, tools=[WEATHER])
    message = first.choices[0].message
    call = message.tool_calls[0]  # type: ignore[index]

    second = client.chat.completions.create(
        model="coaade-mind-1",
        messages=[*messages, message, {"role": "tool", "tool_call_id": call.id, "content": "18 C and sunny"}],
        tools=[WEATHER],
    )
    assert second.choices[0].message.content == "The tool returned: 18 C and sunny"
    assert second.choices[0].finish_reason == "stop"
    assert mock_api.requests[1].body["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"query": "Weather in Paris?"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18 C and sunny"},
    ]


def test_tool_choice_none_gets_a_text_answer(client: Coaade) -> None:
    completion = client.chat.completions.create(
        model="coaade-mind-1", messages=[{"role": "user", "content": "Hi"}], tools=[WEATHER], tool_choice="none"
    )
    assert completion.choices[0].message.content == "You said: Hi"
    assert completion.choices[0].message.tool_calls is None
