import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import openai

from app.clients.llm import LLMResult, LiveLLM, ToolCall
from app.clients.llm_utils import wire_size
from app.services import agent, tools
from app.services.chat import ChatService
from app.settings import load_settings
from app.storage.repo import MemoryRepo
from info_api.auth import Identity


async def _run(repo, llm, settings, text):
    chat = ChatService(repo, None, llm, settings, asyncio.Semaphore(1))
    stream = await chat.start(Identity("alice", "test", "user"), "hidden-token", "", "conv", text, None)
    events = [event async for event in stream]
    outcome = events[-1]["data"]
    return outcome, await repo.spans_for(outcome["request_id"]), await repo.llm_calls_for(outcome["request_id"])


def _settings(**kwargs):
    return replace(load_settings(), **kwargs)


def test_required_input_is_rejected_before_embedding_or_model(monkeypatch):
    def should_not_run(*args, **kwargs):
        raise AssertionError("budget must be enforced before starting work")

    monkeypatch.setattr(agent, "embed", should_not_run)
    model = SimpleNamespace(complete=should_not_run)
    outcome, spans, calls = asyncio.run(_run(MemoryRepo(), model, _settings(max_input_bytes=1), "query"))
    assert outcome["status"] == "limited"
    assert "лимит входа" in outcome["error"]
    assert calls == []
    assert next(span for span in spans if span["name"] == "request")["attributes"]["attempts"] == 0


def test_budgeted_context_keeps_retrieval_and_never_traces_arbitrary_text(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])
    monkeypatch.setattr(tools, "embed", lambda *args, **kwargs: [])
    settings = _settings(min_score=0.5, max_chunks=2)
    text = "private-user-query"
    budget = wire_size([[{"role": "system", "content": settings.prompt}, {"role": "user", "content": text}],
                        agent.TOOL_SCHEMAS]) + 1600
    settings = replace(settings, max_input_bytes=budget)
    captured = []

    class Repo(MemoryRepo):
        async def history(self, *args):
            return [{"role": "user", "request_id": "prev", "content": "private-history" * 1000}]

        async def search_memory(self, *args):
            return [SimpleNamespace(fact_id="fact-1", version=3, memory_key="private-key", value="private-fact")], []

        async def search(self, *args):
            return {
                "filters": ["status=current", "scope"], "index_version": "index-1", "hits": [
                    hit("first", 0.9, "private-document"), hit("second", 0.8, "too-long" * 1000),
                    hit("below-threshold", 0.4, "irrelevant"),
                ],
                "excluded": [{"document_id": "private-excluded"}],
            }

    def hit(ref, score, text):
        return {"document_id": ref, "chunk_id": f"{ref}:1:0", "version": 1, "score": score, "text": text}

    class Model:
        async def complete(self, messages, tools, on_token):
            captured.append(messages)
            assert wire_size([messages, tools]) <= budget
            if len(captured) == 1:
                return LLMResult(tool_calls=[ToolCall("call", "search_knowledge", {"query": text})])
            await on_token("")
            await on_token("answer")
            return LLMResult(text="answer")

    outcome, spans, _ = asyncio.run(_run(Repo(), Model(), settings, text))
    assert outcome["status"] == "completed"
    assert [item["document_id"] for item in outcome["sources"]] == ["first"]
    downstream = json.dumps(captured[-1], ensure_ascii=False)
    assert "private-document" in downstream and "private-fact" in downstream
    assert "too-long" not in downstream and "private-history" not in downstream
    assert "private-excluded" not in downstream
    assert "ranked_hits" not in downstream and "index-1" not in downstream
    assert "private-" not in json.dumps(spans) and "hidden-token" not in json.dumps(spans)
    search = next(span["attributes"] for span in spans if span["name"] == "search")
    assert search["index_version"] == "index-1"
    assert [hit["score"] for hit in search["hits"]] == [0.9, 0.8]
    assert [hit["score"] for hit in search["ranked_hits"]] == [0.9, 0.8, 0.4]
    assert search["excluded_count"] == 1
    context = [span["attributes"] for span in spans if span["name"] == "context"][-1]
    assert context["tool_results"][0]["omitted"]
    assert context["memory"] == [{"fact_id": "fact-1", "version": 3}]


def test_unterminated_model_reply_is_not_added_to_history(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])
    monkeypatch.setenv("LLM_API_KEY", "test-token")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")

    class Stream:
        async def __aiter__(self):
            delta = SimpleNamespace(content="частичный ответ", tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)], usage=None)

        async def close(self):
            pass

    async def create(**kwargs):
        return Stream()

    async def close():
        pass

    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: provider)

    async def run():
        repo = MemoryRepo()
        outcome, _, _ = await _run(repo, LiveLLM(0, 50), _settings(), "query")
        assert outcome["status"] == "failed"
        assert outcome["error"] == "incomplete_model_stream"
        assert await repo.history("conv", 10) == []
        assert all(message["role"] != "assistant" for message in repo.messages)

    asyncio.run(run())


def test_live_retries_consume_request_budgets_and_are_traced(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])
    monkeypatch.setenv("LLM_API_KEY", "hidden-model-token")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    requests = []

    class Stream:
        def __init__(self, content=None, tool_calls=None):
            self.delta = SimpleNamespace(content=content, tool_calls=tool_calls)

        async def __aiter__(self):
            reason = "tool_calls" if self.delta.tool_calls else "stop"
            yield SimpleNamespace(choices=[SimpleNamespace(delta=self.delta, finish_reason=reason)], usage=None)

        async def close(self):
            pass

    async def create(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            raise httpx.ConnectError("hidden-provider-error")
        if len(requests) == 2:
            call = SimpleNamespace(
                index=0, id="call", function=SimpleNamespace(name="get_account", arguments="{}")
            )
            return Stream(tool_calls=[call])
        return Stream(content="answer")

    async def close():
        pass

    async def execute(*args):
        return {"ok": True}

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(agent, "execute", execute)
    settings = _settings(max_llm_calls=3, max_output_tokens=50, max_request_output_tokens=105)
    result, spans, calls = asyncio.run(_run(MemoryRepo(), LiveLLM(0, 50), settings, "query"))
    assert result["status"] == "completed"
    assert [request["max_tokens"] for request in requests] == [50, 50, 5]
    assert [call["status"] for call in calls] == ["failed", "completed", "completed"]
    llm_spans = [span["attributes"] for span in spans if span["name"] == "llm"]
    assert [(span["step"], span["retry"]) for span in llm_spans] == [(1, False), (1, True), (2, False)]
    assert llm_spans[0]["cost_unavailable_reason"] == "usage_unavailable"
    assert llm_spans[1]["ttft_ms"] is not None
    assert "hidden-" not in json.dumps(spans)


def test_local_output_cap_prevents_truncated_tool_execution(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])

    class Model:
        async def complete(self, messages, tools, on_token):
            await on_token("😀😀😀")
            return LLMResult(tool_calls=[ToolCall("call", "get_account", {})])

    settings = _settings(max_request_output_tokens=2)
    outcome, spans, calls = asyncio.run(_run(MemoryRepo(), Model(), settings, "query"))
    assert outcome["status"] == "limited"
    assert outcome["answer"].startswith("😀😀\n")
    assert "😀😀😀" not in outcome["answer"]
    assert len(calls) == 1
    assert all(span["name"] != "tool" for span in spans)


def test_ignored_identity_arguments_cannot_reset_repeat_limit(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])
    attempts, effects = [], []

    class Model:
        async def complete(self, messages, tools, on_token):
            number = str(len(attempts))
            attempts.append(number)
            return LLMResult(tool_calls=[
                ToolCall(number, "get_service_status", {"service_id": "upload", "tenant_id": number})
            ])

    async def execute(name, arguments, turn):
        effects.append(name)
        return {"ok": True}

    monkeypatch.setattr(agent, "execute", execute)
    outcome, _, _ = asyncio.run(_run(MemoryRepo(), Model(), _settings(max_repeated_tool_calls=1), "query"))
    assert outcome["status"] == "limited"
    assert "лимит повторов" in outcome["error"]
    assert len(attempts) == 2 and effects == ["get_service_status"]


def test_malformed_provider_arguments_do_not_reach_argumentless_tool(monkeypatch):
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [])
    invoked = []

    class Model:
        async def complete(self, messages, tools, on_token):
            if messages[-1]["role"] == "tool":
                assert json.loads(messages[-1]["content"])["error"] == "invalid_arguments"
                await on_token("answer")
                return LLMResult(text="answer")
            return LLMResult(tool_calls=[ToolCall("call", "get_account", {"_raw": "{hidden"})])

    async def execute(*args):
        invoked.append(args)
        return {"ok": True}

    monkeypatch.setattr(agent, "execute", execute)
    outcome, spans, _ = asyncio.run(_run(MemoryRepo(), Model(), _settings(), "query"))
    assert outcome["answer"] == "answer"
    assert not invoked
    assert "{hidden" not in json.dumps(spans)
