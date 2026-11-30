# Coaade Python SDK

The official Python library for the [Coaade model API](https://docs.coaade.com/docs/api/chat-completions). Call Coaade Mind 1.0 and Coaade Code 2.0 from Python 3.9 or later, with sync and async clients, streaming, tool calling, typed responses and automatic retries.

## Install

```bash
pip install coaade
```

## Quickstart

Create an API key with **Call models** turned on in the [Coaade Console](https://platform.coaade.com/api-keys), and save it in the `COAADE_API_KEY` environment variable.

```python
from coaade import Coaade

client = Coaade()  # reads COAADE_API_KEY

completion = client.chat.completions.create(
    model="coaade-mind-1",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a haiku about databases."},
    ],
)
print(completion.choices[0].message.content)
```

Responses are typed dataclasses: `completion.choices[0].finish_reason` is `"stop"`, or `"length"` when the answer reached `max_tokens`, and `completion.usage` holds the token counts.

| Model id | Name | Plans |
| --- | --- | --- |
| `coaade-mind-1` | Coaade Mind 1.0 | All plans |
| `coaade-code-2` | Coaade Code 2.0 | Pro, Team and Enterprise |

`client.models.list()` returns the models your key can call. With Coaade Mind, `reasoning_effort` sets how much it thinks before it answers: `"off"`, `"low"` (the default) or `"high"`. Its thinking is never returned.

`create()` also takes `temperature` (0 to 2), `max_tokens` (or `max_completion_tokens`), `stream`, `stream_options`, `tools`, `tool_choice` and `parallel_tool_calls`.

### Async

`AsyncCoaade` has the same methods, to `await`:

```python
import asyncio

from coaade import AsyncCoaade


async def main() -> None:
    async with AsyncCoaade() as client:
        completion = await client.chat.completions.create(
            model="coaade-mind-1",
            messages=[{"role": "user", "content": "Hello"}],
        )
        print(completion.choices[0].message.content)


asyncio.run(main())
```

## Streaming

With `stream=True`, `create()` returns a stream of typed `ChatCompletionChunk` objects as the answer is written. Use it in a `with` block so the connection is closed even if you stop early.

```python
with client.chat.completions.create(
    model="coaade-mind-1",
    messages=[{"role": "user", "content": "Count to five."}],
    stream=True,
    stream_options={"include_usage": True},
) as stream:
    for chunk in stream:
        if chunk.choices:
            print(chunk.choices[0].delta.content or "", end="", flush=True)

    completion = stream.get_final_completion()

print()
print(completion.usage)
```

`stream.get_final_completion()` reads whatever is left of the stream and returns the whole answer as one `ChatCompletion`: the text and tool calls joined, the finish reason and, with `include_usage`, the usage. `stream.get_final_message()` returns just the message. Call either one without iterating to wait for the whole answer.

With `AsyncCoaade`, use `async with` and `async for`, and `await stream.get_final_completion()`.

If the request fails after the stream has started, iterating raises an `APIError` with the API's `code` and `message`.

## Tools

Describe functions in `tools`, and the model can ask you to call them. Your code runs each call and sends the result back in a `tool` message, then the model answers with it.

```python
import json

from coaade import Coaade

client = Coaade()

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def get_weather(city: str) -> str:
    return f"18 C and sunny in {city}"  # call your weather service here


messages = [{"role": "user", "content": "What's the weather in Paris?"}]
completion = client.chat.completions.create(model="coaade-mind-1", messages=messages, tools=tools)
message = completion.choices[0].message

while message.tool_calls:
    messages.append(message)  # send the assistant's tool calls back as they came
    for call in message.tool_calls:
        args = json.loads(call.function.arguments)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": get_weather(args["city"])})
    completion = client.chat.completions.create(model="coaade-mind-1", messages=messages, tools=tools)
    message = completion.choices[0].message

print(message.content)
```

- `tool_choice` is `"auto"` (the model decides), `"none"`, `"required"`, or `{"type": "function", "function": {"name": "get_weather"}}` to call that function.
- `parallel_tool_calls=False` asks for at most one tool call per answer.
- `call.function.arguments` is JSON text written by the model. Check it before you act on it.
- When streaming, tool calls arrive in pieces in `chunk.choices[0].delta.tool_calls`. `stream.get_final_message().tool_calls` has them joined.

Tool calling is rolling out on the API. Until it's available, a request with `tools` gets `400 tools_not_supported` (a `BadRequestError`).

## Errors and retries

Every error the SDK raises is a `coaade.CoaadeError`, and every failed request raises a `coaade.APIError`:

| Error | When |
| --- | --- |
| `BadRequestError` | 400 or 422: the request is invalid |
| `AuthenticationError` | 401: the API key is missing, malformed or unknown |
| `PermissionDeniedError` | 403: the key has no model access, or its plan doesn't include the model |
| `NotFoundError` | 404: no such model |
| `RateLimitError` | 429: a rate or fair-use limit was hit, or the model is busy |
| `InternalServerError` | 5xx: the API or the model failed |
| `APIStatusError` | Any other error status, such as 413 `context_length_exceeded`. The base of the six above |
| `APIConnectionError` | The API couldn't be reached, or the connection broke |
| `APITimeoutError` | No answer within the timeout. A kind of `APIConnectionError` |

An `APIError` has `message`, `type`, `code` (branch on this), `param`, `status_code` and `request_id`, the response's `x-request-id`. Quote the request id if you contact support. Status errors also have the response `headers`, including any `x-ratelimit-*` headers, and a `RateLimitError` has `retry_after`, in seconds.

```python
import coaade

client = coaade.Coaade()

try:
    client.chat.completions.create(model="coaade-code-2", messages=[{"role": "user", "content": "Hello"}])
except coaade.RateLimitError as e:
    print(f"Limited ({e.code}); try again in {e.retry_after} s")
except coaade.APIStatusError as e:
    print(e.status_code, e.code, e.message, e.request_id)
except coaade.APIConnectionError:
    print("Couldn't reach the Coaade API")
```

The SDK retries a request that failed with a connection error, a timeout, 408, 409, 429 or 5xx, twice by default. It waits with exponential backoff and jitter (about 0.5 s, then 1 s, doubling up to 8 s). When the response has a `Retry-After` header, it waits that long instead. If `Retry-After` asks for more than 60 seconds, the error is raised at once so you can decide. Other 4xx errors are never retried. A stream is retried only until it starts.

Set `max_retries=0` to turn retries off.

## Configuration

```python
from coaade import Coaade

client = Coaade(
    api_key="coaade_sk_...",  # default: the COAADE_API_KEY environment variable
    base_url="https://api.coaade.com/v1",  # default: COAADE_BASE_URL, else this URL
    timeout=30.0,  # seconds; default 60
    max_retries=3,  # default 2
    default_headers={"X-My-App": "reports"},  # sent with every request
)
```

| Option | Default | Description |
| --- | --- | --- |
| `api_key` | `COAADE_API_KEY` | A `coaade_sk_` key with **Call models** on |
| `base_url` | `COAADE_BASE_URL`, else `https://api.coaade.com/v1` | Where the API is |
| `timeout` | `60` | Seconds to wait for the API, and between two events of a stream. Also takes an `httpx.Timeout` |
| `max_retries` | `2` | Retries after a retryable failure |
| `default_headers` | none | Headers to send with every request |

Keep keys out of your source code: read them from the environment or a secrets manager. Requests send a `User-Agent` of `coaade-python/<version>`.

A client keeps its connections open for reuse. Create one and share it, and close it when you're done with `client.close()` (`await client.aclose()` for `AsyncCoaade`), or use it in a `with` block.

## Requirements

Python 3.9 or later. The SDK depends on [httpx](https://www.python-httpx.org/) and [anyio](https://anyio.readthedocs.io/).

## License

MIT. See [LICENSE](LICENSE).
