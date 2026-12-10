import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from app.clients import llm, llm_types, scripted_llm
from app.clients.llm_utils import _estimate


async def _ignore_token(token):
    pass


def _collector(items):
    async def on_token(token):
        items.append(token)

    return on_token


class _Stream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = next(self.chunks)
        except StopIteration:
            raise StopAsyncIteration
        if isinstance(chunk, Exception):
            raise chunk
        return chunk

    async def close(self):
        self.closed = True


def test_legacy_imports_and_shared_types():
    assert llm.LLMResult is llm_types.LLMResult
    assert llm.ToolCall is llm_types.ToolCall
    assert llm.ScriptedLLM is scripted_llm.ScriptedLLM
    assert llm._plan is scripted_llm._plan
    call = llm.ToolCall("id", "search", {"query": "тест"})
    assert call.as_message_part() == {
        "id": "id",
        "type": "function",
        "function": {"name": "search", "arguments": '{"query": "тест"}'},
    }
    first, second = llm.LLMResult(), llm.LLMResult()
    first.tool_calls.append(call)
    assert second.tool_calls == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Подготовь обращение: медленный поиск", [("propose_ticket", {
            "service_id": "search", "subject": "медленный поиск",
            "description": "Подготовь обращение: медленный поиск", "priority": "P2",
        })]),
        ("Покажи статус T123", [("get_ticket", {"ticket_id": "T123"})]),
        ("Не работает вход и SSO", [
            ("get_account", {}), ("get_service_status", {"service_id": "auth"}),
            ("search_knowledge", {"query": "Не работает вход и SSO"}),
        ]),
        ("Запомни тариф", [("save_memory", {"memory_key": "note", "value": "Запомни тариф"})]),
    ],
)
def test_scripted_planning(text, expected):
    emitted = []
    result = asyncio.run(llm.ScriptedLLM().complete(
        [{"role": "user", "content": text}], [], _collector(emitted)
    ))
    assert [(call.name, call.arguments) for call in result.tool_calls] == expected
    assert [call.call_id for call in result.tool_calls] == [
        f"call-{index}" for index in range(len(expected))
    ]
    assert result.output_tokens == _estimate([call.as_message_part() for call in result.tool_calls])
    assert result.ttft_ms is None
    assert emitted == []


def test_scripted_answer_and_cancellation():
    messages = [
        {"role": "system", "content": "Память: заметка"},
        {"role": "user", "content": "вопрос"},
        {"role": "tool", "content": "результат"},
    ]
    emitted = []
    result = asyncio.run(llm.ScriptedLLM().complete(messages, [], _collector(emitted)))
    assert result.text == "Память: заметка\nрезультат"
    assert emitted == [result.text]
    assert result.input_tokens == _estimate([messages, []])
    assert result.output_tokens == _estimate(result.text)
    assert result.ttft_ms is not None
    async def cancel_in_callback(token):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(llm.ScriptedLLM().complete(messages, [], cancel_in_callback))


def _chunk(content=None, tool_calls=None, usage=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=usage)


def _tool(index, call_id, name, arguments):
    return SimpleNamespace(
        index=index, id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _mock_live(monkeypatch, create):
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_API_KEY", "unused")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    async def close():
        pass

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: fake)
    return llm.LiveLLM(temperature=0.2, max_output_tokens=50)


def test_live_closes_client_on_failure(monkeypatch):
    closed = []
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_API_KEY", "unused")
    async def create(**kwargs):
        raise ValueError

    async def close():
        closed.append(True)

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: fake)
    with pytest.raises(ValueError):
        asyncio.run(llm.LiveLLM(0, 50).complete([], [], _ignore_token))
    assert closed == [True]


def test_live_stream_assembles_calls_and_usage(monkeypatch):
    requests = []

    streams = []

    async def create(**kwargs):
        requests.append(kwargs)
        stream = _Stream([
            _chunk("Привет", [_tool(0, "call-1", "search_", '{"query":')]),
            _chunk("!", [_tool(0, None, "knowledge", '"тест"}'),
                          _tool(1, "call-2", "broken", "{")]),
            _chunk(finish_reason="tool_calls"),
            SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=7, completion_tokens=4)),
        ])
        streams.append(stream)
        return stream

    live = _mock_live(monkeypatch, create)
    emitted = []
    messages = [{"role": "user", "content": "вопрос"}]
    result = asyncio.run(live.complete(messages, [{"type": "function"}], _collector(emitted)))
    assert streams[0].closed
    assert emitted == ["Привет", "!"]
    assert result.text == "Привет!"
    assert [(call.call_id, call.name, call.arguments) for call in result.tool_calls] == [
        ("call-1", "search_knowledge", {"query": "тест"}),
        ("call-2", "broken", {"_raw": "{"}),
    ]
    assert (result.input_tokens, result.output_tokens, result.estimated) == (7, 4, False)
    assert result.model == "test-model"
    assert result.ttft_ms is not None
    assert requests[0]["messages"] == messages
    assert requests[0]["stream_options"] == {"include_usage": True}
    assert json.loads(result.tool_calls[0].as_message_part()["function"]["arguments"]) == {"query": "тест"}


def test_live_retry_and_estimated_usage(monkeypatch):
    attempts = []

    async def create(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise httpx.ConnectError("offline")
        return _Stream([_chunk("ответ"), _chunk(finish_reason="stop")])

    live = _mock_live(monkeypatch, create)
    messages = [{"role": "user", "content": "вопрос"}]
    attempt_log = []
    result = asyncio.run(live.complete(messages, [], _ignore_token, on_attempt=attempt_log.append))
    assert len(attempts) == 2
    assert attempts[0]["tools"] is None
    assert (result.status, result.attempt, result.estimated) == ("completed", 2, True)
    assert (result.input_tokens, result.output_tokens) == (_estimate([messages, []]), _estimate("ответ"))
    assert [(attempt.attempt, attempt.status) for attempt in attempt_log] == [(1, "failed"), (2, "completed")]


def test_live_closes_stream_before_retry(monkeypatch):
    streams = []

    async def create(**kwargs):
        stream = _Stream([httpx.ConnectError("offline")] if not streams else [_chunk("ответ", finish_reason="stop")])
        streams.append(stream)
        return stream

    result = asyncio.run(_mock_live(monkeypatch, create).complete([], [], _ignore_token))
    assert (result.status, result.attempt) == ("completed", 2)
    assert all(stream.closed for stream in streams)


def test_live_retries_respect_external_timeout(monkeypatch):
    attempts = []

    async def create(**kwargs):
        attempts.append(kwargs)
        raise httpx.ConnectError("offline")

    async def run():
        async with asyncio.timeout(0.05):
            await _mock_live(monkeypatch, create).complete([], [], _ignore_token)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert len(attempts) == 1
    assert attempts[0]["timeout"] == 20.0


@pytest.mark.parametrize(("ending", "error"), [
    ([], "incomplete_model_stream"),
    ([httpx.ConnectError("offline")], "ConnectError"),
])
def test_live_does_not_retry_after_emitting(monkeypatch, ending, error):
    attempts = []

    streams = []

    async def create(**kwargs):
        attempts.append(kwargs)
        stream = _Stream([_chunk("часть"), *ending])
        streams.append(stream)
        return stream

    live = _mock_live(monkeypatch, create)
    emitted = []
    result = asyncio.run(live.complete([], [], _collector(emitted)))
    assert emitted == ["часть"]
    assert (result.status, result.error, result.attempt) == ("failed", error, 1)
    assert len(attempts) == 1
    assert streams[0].closed


def test_live_cancellation_during_stream(monkeypatch):
    stream = _Stream([_chunk("первая"), _chunk("вторая")])

    async def create(**kwargs):
        return stream

    live = _mock_live(monkeypatch, create)
    emitted = []
    attempts = []

    async def on_token(token):
        emitted.append(token)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(live.complete([], [], on_token, on_attempt=attempts.append))
    assert emitted == ["первая"]
    assert stream.closed
    assert [attempt.status for attempt in attempts] == ["cancelled"]


def test_live_cancellation_while_waiting_for_stream_closes_resources(monkeypatch):
    closed = []

    class WaitingStream(_Stream):
        async def __anext__(self):
            ready.set()
            await asyncio.Event().wait()

    stream = WaitingStream([])

    async def create(**kwargs):
        return stream

    async def close():
        closed.append(True)

    async def run():
        nonlocal ready
        ready = asyncio.Event()
        monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
        monkeypatch.setenv("LLM_API_KEY", "unused")
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: fake)
        task = asyncio.create_task(llm.LiveLLM(0, 50).complete([], [], _ignore_token))
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    ready = None
    asyncio.run(run())
    assert stream.closed
    assert closed == [True]


def test_live_retries_are_bounded(monkeypatch):
    attempts = []

    async def create(**kwargs):
        attempts.append(kwargs)
        raise httpx.ConnectError("offline")

    result = asyncio.run(_mock_live(monkeypatch, create).complete([], [], _ignore_token))
    assert len(attempts) == 3
    assert (result.status, result.error, result.attempt) == ("failed", "ConnectError", 3)


def test_live_uses_dynamic_caps_and_drops_incomplete_tool_call(monkeypatch):
    requests = []

    async def create(**kwargs):
        requests.append(kwargs)
        return _Stream([
            _chunk(tool_calls=[_tool(0, "part", "get_account", "{")]),
            _chunk(finish_reason="length"),
        ])

    result = asyncio.run(_mock_live(monkeypatch, create).complete(
        [], [], _ignore_token, max_attempts=1, max_output_tokens=7,
    ))
    assert [request["max_tokens"] for request in requests] == [7]
    assert result.status == "limited"
    assert result.tool_calls == []
    assert result.ttft_ms is not None
    assert result.output_tokens == _estimate("get_account{")


@pytest.mark.parametrize(("code", "retry"), [(429, True), (501, True), (403, False)])
def test_live_retry_policy_records_http_status(monkeypatch, code, retry):
    log = []

    async def create(**kwargs):
        if not log:
            response = httpx.Response(code, request=httpx.Request("POST", "https://example.invalid"))
            raise openai.APIStatusError("upstream detail", response=response, body=None)
        return _Stream([_chunk("answer", finish_reason="stop")])

    result = asyncio.run(_mock_live(monkeypatch, create).complete(
        [], [], _ignore_token, on_attempt=log.append,
    ))
    assert log[0].provider_status == code
    assert log[0].error == "APIStatusError"
    assert len(log) == 1 + retry
    assert result.status == ("completed" if retry else "failed")
