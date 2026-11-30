"""The request and response types of the Coaade model API.

Requests take plain dicts, described by the ``*Param`` TypedDicts. Responses are dataclasses that you read by
attribute (``completion.choices[0].message.content``). Fields the API adds later are ignored until the SDK knows them.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    Any,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Type,
    TypedDict,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

__all__ = [
    "ChatModel",
    "ReasoningEffort",
    "FinishReason",
    "TextContentPartParam",
    "SystemMessageParam",
    "DeveloperMessageParam",
    "UserMessageParam",
    "AssistantMessageParam",
    "ToolMessageParam",
    "MessageParam",
    "ToolCallFunctionParam",
    "ToolCallParam",
    "FunctionDefinitionParam",
    "ToolParam",
    "NamedToolChoiceFunctionParam",
    "NamedToolChoiceParam",
    "ToolChoiceParam",
    "StreamOptionsParam",
    "APIObject",
    "CompletionUsage",
    "ToolCallFunction",
    "ToolCall",
    "ChatCompletionMessage",
    "ChatCompletionChoice",
    "ChatCompletion",
    "ToolCallDeltaFunction",
    "ToolCallDelta",
    "ChatCompletionChunkDelta",
    "ChatCompletionChunkChoice",
    "ChatCompletionChunk",
    "Model",
    "ModelList",
]

ChatModel = Literal["coaade-mind-1", "coaade-code-2"]
"""The models the API serves. ``GET /v1/models`` lists the ones your key's plan can call."""

ReasoningEffort = Literal["off", "low", "high"]
"""How much Coaade Mind thinks before it answers. The default is ``"low"``; other models ignore it."""

FinishReason = Literal["stop", "length", "tool_calls"]
"""Why the answer ended: it was done, it hit ``max_tokens``, or the model is calling tools."""


# Requests


class TextContentPartParam(TypedDict):
    type: Literal["text"]
    text: str


class SystemMessageParam(TypedDict):
    role: Literal["system"]
    content: Union[str, List[TextContentPartParam]]


class DeveloperMessageParam(TypedDict):
    """Treated like a system message."""

    role: Literal["developer"]
    content: Union[str, List[TextContentPartParam]]


class UserMessageParam(TypedDict):
    role: Literal["user"]
    content: Union[str, List[TextContentPartParam]]


class ToolCallFunctionParam(TypedDict):
    name: str
    arguments: str


class ToolCallParam(TypedDict):
    id: str
    type: Literal["function"]
    function: ToolCallFunctionParam


class _AssistantMessageRequired(TypedDict):
    role: Literal["assistant"]


class AssistantMessageParam(_AssistantMessageRequired, total=False):
    """An earlier answer. To continue after tool calls, send the assistant message that made them."""

    content: Optional[Union[str, List[TextContentPartParam]]]
    tool_calls: List[ToolCallParam]


class ToolMessageParam(TypedDict):
    """The result of a tool call, sent back to the model."""

    role: Literal["tool"]
    tool_call_id: str
    content: Union[str, List[TextContentPartParam]]


MessageParam = Union[
    SystemMessageParam,
    DeveloperMessageParam,
    UserMessageParam,
    AssistantMessageParam,
    ToolMessageParam,
]


class _FunctionDefinitionRequired(TypedDict):
    name: str


class FunctionDefinitionParam(_FunctionDefinitionRequired, total=False):
    description: str
    # The function's arguments, as a JSON Schema object
    parameters: Dict[str, Any]
    strict: bool


class ToolParam(TypedDict):
    """A function the model may call. Your code runs it, then sends the result back in a tool message."""

    type: Literal["function"]
    function: FunctionDefinitionParam


class NamedToolChoiceFunctionParam(TypedDict):
    name: str


class NamedToolChoiceParam(TypedDict):
    type: Literal["function"]
    function: NamedToolChoiceFunctionParam


ToolChoiceParam = Union[Literal["none", "auto", "required"], NamedToolChoiceParam]
"""``"auto"`` (the default with tools) lets the model decide, ``"none"`` calls no tool, ``"required"`` calls at least
one, and ``{"type": "function", "function": {"name": ...}}`` calls that one."""


class StreamOptionsParam(TypedDict, total=False):
    # End the stream with one more chunk that carries the token usage (and no choices)
    include_usage: bool


# Responses

_T = TypeVar("_T", bound="APIObject")
_HINTS: Dict[type, Dict[str, Any]] = {}


class APIObject:
    """The base of the response types: dataclasses built from the API's JSON."""

    __dataclass_fields__: ClassVar[Dict[str, Any]]

    @classmethod
    def from_dict(cls: Type[_T], data: Mapping[str, Any]) -> _T:
        """Build the object from the API's JSON. Keys the class doesn't know are ignored."""
        hints = _HINTS.get(cls)
        if hints is None:
            hints = _HINTS[cls] = get_type_hints(cls)
        values = {f.name: _convert(hints[f.name], data[f.name]) for f in dataclasses.fields(cls) if f.name in data}
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        """The object as JSON-ready dicts and lists, leaving out fields that are None."""
        data: Dict[str, Any] = _drop_none(dataclasses.asdict(self))
        return data


def _convert(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if origin is Union:
        inner = [arg for arg in get_args(tp) if arg is not type(None)]
        return _convert(inner[0], value) if len(inner) == 1 else value
    if origin is list:
        (item,) = get_args(tp)
        return [_convert(item, v) for v in value] if isinstance(value, list) else value
    if isinstance(tp, type) and issubclass(tp, APIObject) and isinstance(value, Mapping):
        return tp.from_dict(value)
    return value


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


@dataclass
class CompletionUsage(APIObject):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class ToolCallFunction(APIObject):
    name: str
    arguments: str
    """The arguments as JSON text, as the model wrote them. Parse them and check them before you act on them."""


@dataclass
class ToolCall(APIObject):
    id: str
    function: ToolCallFunction
    type: Literal["function"] = "function"


@dataclass
class ChatCompletionMessage(APIObject):
    """The assistant's answer. Append it to ``messages`` as is to continue the conversation."""

    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


@dataclass
class ChatCompletionChoice(APIObject):
    index: int
    message: ChatCompletionMessage
    finish_reason: Optional[FinishReason] = None
    logprobs: Optional[Any] = None


@dataclass
class ChatCompletion(APIObject):
    id: str
    created: int
    """When the completion was made, in Unix seconds."""
    model: str
    choices: List[ChatCompletionChoice]
    object: Literal["chat.completion"] = "chat.completion"
    usage: Optional[CompletionUsage] = None


@dataclass
class ToolCallDeltaFunction(APIObject):
    name: Optional[str] = None
    arguments: Optional[str] = None
    """A slice of the arguments' JSON text: join the slices of a call, in order."""


@dataclass
class ToolCallDelta(APIObject):
    index: int
    """Which tool call of the answer this slice belongs to."""
    id: Optional[str] = None
    type: Optional[Literal["function"]] = None
    function: Optional[ToolCallDeltaFunction] = None


@dataclass
class ChatCompletionChunkDelta(APIObject):
    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCallDelta]] = None


@dataclass
class ChatCompletionChunkChoice(APIObject):
    index: int
    delta: ChatCompletionChunkDelta
    finish_reason: Optional[FinishReason] = None


@dataclass
class ChatCompletionChunk(APIObject):
    id: str
    created: int
    model: str
    choices: List[ChatCompletionChunkChoice]
    """Empty in the last chunk of a stream with ``include_usage``, which carries ``usage`` instead."""
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    usage: Optional[CompletionUsage] = None


@dataclass
class Model(APIObject):
    id: str
    created: int
    owned_by: str
    object: Literal["model"] = "model"


@dataclass
class ModelList(APIObject):
    data: List[Model]
    object: Literal["list"] = "list"
