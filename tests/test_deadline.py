import asyncio
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.clients.llm import LLMResult, LiveLLM, ToolCall
from app.main import authenticate, create_app
from app.services import agent
from app.services.deadline import Deadline
from app.services.deadline_middleware import ChatDeadlineMiddleware
from app.settings import load_settings
from app.storage.repo import MemoryRepo


def test_deadline_reports_remaining_time():
    deadline = Deadline(0.05)
    assert 0 < deadline.remaining() <= 0.05


def test_retry_delay_is_bounded_by_remaining_time(monkeypatch):
    import openai

    async def run():
        attempts, closed = [], asyncio.Event()

        class FakeClient:
            async def close(self):
                closed.set()

        async def attempt(*args):
            attempts.append(1)
            return LLMResult(status="failed"), True

        async def token(_text):
            pass

        monkeypatch.setenv("LLM_BASE_URL", "http://test")
        monkeypatch.setenv("LLM_API_KEY", "test")
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: FakeClient())
        model = LiveLLM(0, 100)
        monkeypatch.setattr(model, "_attempt", attempt)
        deadline = Deadline(0.05)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout_at(deadline.end):
                await model.complete([], [], token)
        assert time.monotonic() - started < 0.5
        assert attempts == [1]
        assert closed.is_set()

    asyncio.run(run())


def test_slow_consumer_has_bounded_queue_and_disconnect_releases_worker(monkeypatch):
    async def run():
        finished = asyncio.Event()
        produced = []

        async def producer(turn, emit, deadline):
            while len(produced) < 1000:
                await emit({"event": "token", "data": {"text": "x"}})
                produced.append(1)

        monkeypatch.setattr(agent, "_run", producer)
        turn = SimpleNamespace(
            settings=replace(load_settings(), max_request_seconds=5),
            state=SimpleNamespace(request_id="r"),
            deadline=Deadline(5),
        )
        stream = agent.iter_events(turn, on_finished=finished.set)
        assert (await anext(stream))["event"] == "token"
        assert produced == []
        await stream.aclose()
        assert finished.is_set()
        assert produced == []

    asyncio.run(run())


def test_deadline_covers_dependency_resolution():
    settings = replace(load_settings(), max_request_seconds=0.1)
    app = create_app(repo=MemoryRepo(), domain=object(), llm=object(), settings=settings)
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def slow_auth():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    app.dependency_overrides[authenticate] = slow_auth
    with TestClient(app) as client:
        started = time.monotonic()
        response = client.post("/api/chat", json={"conversation_id": "c1", "text": "test"})
        assert time.monotonic() - started < 0.8
        assert entered.is_set() and cancelled.is_set()
        assert response.status_code == 504
        assert response.json()["detail"] == "request_deadline_exceeded"


def test_blocked_preparation_returns_504_and_cleans_up(monkeypatch):
    entered, finished = asyncio.Event(), asyncio.Event()

    class Repo(MemoryRepo):
        async def ensure_conversation(self, *args, **kwargs):
            entered.set()
            try:
                await asyncio.sleep(30)
            finally:
                finished.set()

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    repo = Repo()
    settings = replace(load_settings(), max_request_seconds=0.2, max_parallel=1)
    app = create_app(repo=repo, domain=object(), llm=object(), settings=settings)
    headers = {"Authorization": "Bearer dev-student"}
    with TestClient(app) as client:
        started = time.monotonic()
        response = client.post("/api/chat", headers=headers, json={"conversation_id": "c1", "text": "test"})
        assert entered.is_set()
        assert time.monotonic() - started < 2
        assert response.status_code == 504
        assert response.json()["detail"] == "request_deadline_exceeded"
        assert finished.is_set()
        assert not app.state.slots.locked()
        assert repo.requests == {}


def test_blocked_llm_is_cancelled_and_releases_slot(monkeypatch):
    entered, finished = asyncio.Event(), asyncio.Event()

    class BlockingLLM:
        async def complete(self, messages, tools, on_token):
            await on_token("начало")
            entered.set()
            try:
                await asyncio.sleep(30)
            finally:
                finished.set()

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    repo = MemoryRepo()
    settings = replace(load_settings(), max_request_seconds=0.2, max_parallel=1)
    app = create_app(repo=repo, domain=object(), llm=BlockingLLM(), settings=settings)
    headers = {"Authorization": "Bearer dev-student"}
    with TestClient(app) as client:
        started = time.monotonic()
        response = client.post("/api/chat", headers=headers, json={"conversation_id": "c1", "text": "test"})
        elapsed = time.monotonic() - started
        assert entered.is_set()
        assert elapsed < 2
        payloads = [json.loads(line[5:].strip()) for line in response.text.splitlines() if line.startswith("data:")]
        assert any(item.get("text") == "начало" for item in payloads)
        assert any(item.get("error") == "request_deadline_exceeded" for item in payloads)
        assert "event: done" not in response.text
        assert finished.is_set()
        assert not app.state.slots.locked()
        request = next(iter(repo.requests.values()))
        assert request.status == "failed"
        assert request.error == "исчерпан срок запроса"
        assert client.portal.call(repo.history, "c1", 10) == []


def test_blocked_tool_stops_before_following_tool(monkeypatch):
    entered, finished = asyncio.Event(), asyncio.Event()
    calls = []

    class ToolLLM:
        async def complete(self, messages, tools, on_token):
            return LLMResult(tool_calls=[
                ToolCall("1", "get_account", {}),
                ToolCall("2", "delete_memory", {"memory_key": "x"}),
            ])

    class Repo(MemoryRepo):
        async def finish_request(self, *args, **kwargs):
            try:
                return await super().finish_request(*args, **kwargs)
            finally:
                finished.set()

    async def blocked_tool(name, arguments, ctx):
        calls.append(name)
        entered.set()
        await asyncio.sleep(30)
        return {"ok": True}

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    monkeypatch.setattr(agent, "execute", blocked_tool)
    repo = Repo()
    settings = replace(load_settings(), max_request_seconds=0.2)
    app = create_app(repo=repo, domain=object(), llm=ToolLLM(), settings=settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", headers={"Authorization": "Bearer dev-student"},
            json={"conversation_id": "c1", "text": "test"},
        )
        assert entered.is_set()
        assert "event: error" in response.text
        assert "event: done" not in response.text
        assert finished.is_set()
        assert calls == ["get_account"]
        assert next(iter(repo.requests.values())).status == "failed"
        assert client.portal.call(repo.history, "c1", 10) == []


def test_deadline_during_persistence_does_not_leave_completed_history(monkeypatch):
    entered, finished = asyncio.Event(), asyncio.Event()

    class QuickLLM:
        async def complete(self, messages, tools, on_token):
            await on_token("ответ")
            return LLMResult(text="ответ")

    class Repo(MemoryRepo):
        async def finish_request(self, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                await asyncio.sleep(30)
            result = await super().finish_request(*args, **kwargs)
            if args[1] == "failed":
                finished.set()
            return result

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    repo = Repo()
    app = create_app(
        repo=repo, domain=object(), llm=QuickLLM(),
        settings=replace(load_settings(), max_request_seconds=0.2),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", headers={"Authorization": "Bearer dev-student"},
            json={"conversation_id": "c1", "text": "test"},
        )
        assert entered.is_set()
        assert "event: error" in response.text
        assert "event: done" not in response.text
        assert finished.is_set()
        assert next(iter(repo.requests.values())).status == "failed"
        assert client.portal.call(repo.history, "c1", 10) == []


def test_client_cancellation_releases_slot(monkeypatch):
    async def run():
        entered, cancelled = asyncio.Event(), asyncio.Event()

        class BlockingLLM:
            async def complete(self, messages, tools, on_token):
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        class QuickLLM:
            async def complete(self, messages, tools, on_token):
                await on_token("ответ")
                return LLMResult(text="ответ")

        monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
        repo = MemoryRepo()
        app = create_app(repo=repo, domain=object(), llm=BlockingLLM(),
                         settings=replace(load_settings(), max_request_seconds=5, max_parallel=1))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post(
                "/api/chat", headers={"Authorization": "Bearer dev-student"},
                json={"conversation_id": "c1", "text": "test"},
            ))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                busy = await client.post("/api/chat", headers={"Authorization": "Bearer dev-student"},
                                         json={"conversation_id": "c2", "text": "test"})
                assert busy.status_code == 429
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            await asyncio.wait_for(cancelled.wait(), 2)
            assert not app.state.slots.locked()
            assert next(iter(repo.requests.values())).status == "cancelled"
            assert await repo.history("c1", 10) == []
            app.state.llm = QuickLLM()
            response = await asyncio.wait_for(client.post(
                "/api/chat", headers={"Authorization": "Bearer dev-student"},
                json={"conversation_id": "c2", "text": "test"},
            ), 2)
            assert response.status_code == 200 and "event: done" in response.text

    asyncio.run(run())


def test_deadline_bounds_blocked_asgi_send():
    async def run():
        entered, cancelled = asyncio.Event(), asyncio.Event()
        messages = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"token", "more_body": True})

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body") == b"token":
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            messages.append(message)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "method": "POST", "path": "/api/chat"}
        await asyncio.wait_for(ChatDeadlineMiddleware(app, 0.1)(scope, receive, send), 1)
        assert entered.is_set() and cancelled.is_set()
        assert messages[0]["status"] == 200
        assert b"event: error" in messages[-1]["body"]
        assert not any(b"event: done" in message.get("body", b"") for message in messages)

    asyncio.run(run())


def test_deadline_does_not_hang_if_error_send_also_blocks():
    async def run():
        attempts = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"token", "more_body": True})

        async def send(message):
            attempts.append(message)
            if message["type"] == "http.response.body":
                await asyncio.Event().wait()

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "method": "POST", "path": "/api/chat"}
        await asyncio.wait_for(ChatDeadlineMiddleware(app, 0.1)(scope, receive, send), 1)
        assert len(attempts) == 3
        assert b"event: error" in attempts[-1]["body"]
        assert not any(b"event: done" in message.get("body", b"") for message in attempts)

    asyncio.run(run())
