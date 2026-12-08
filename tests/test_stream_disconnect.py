import asyncio
import json
from dataclasses import replace

import httpx
from fastapi.testclient import TestClient

from app.clients.llm import LLMResult, ToolCall
from app.main import create_app
from app.services import agent
from app.services.chat import ChatService
from app.services.deadline import Deadline
from app.settings import ROOT, load_settings
from app.storage.repo import MemoryRepo
from info_api.auth import Identity


def test_baseline_accepts_eight_parallel_requests_and_rejects_ninth(monkeypatch):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        count = 0

        class BlockingModel:
            async def complete(self, messages, tools, on_token):
                nonlocal count
                count += 1
                if count == 8:
                    entered.set()
                await release.wait()
                await on_token("Ответ")
                return LLMResult(text="Ответ")

        monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
        settings = load_settings(ROOT / "config" / "baseline.json")
        app = create_app(repo=MemoryRepo(), domain=object(), llm=BlockingModel(), settings=settings)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer dev-student"},
        ) as client:
            def send(index):
                return client.post("/api/chat", json={"conversation_id": str(index), "text": "test"})

            pending = [asyncio.create_task(send(index)) for index in range(8)]
            try:
                await asyncio.wait_for(entered.wait(), 3)
                assert (await asyncio.wait_for(send(8), 3)).status_code == 429
                assert count == 8
            finally:
                release.set()
                responses = await asyncio.wait_for(asyncio.gather(*pending), 4)
            assert all(response.status_code == 200 and "event: done" in response.text for response in responses)
            assert (await send(9)).status_code == 200

    asyncio.run(run())


def test_closing_unstarted_stream_cancels_request_and_releases_slot():
    async def run():
        repo = MemoryRepo()
        settings = replace(load_settings(), max_parallel=1)
        slots = asyncio.Semaphore(1)
        service = ChatService(repo, object(), object(), settings, slots)
        stream = await service.start(
            Identity("alice", "aurora", "user"), "token", "", "c", "test", None, Deadline(5)
        )
        await stream.aclose()
        assert not slots.locked()
        assert next(iter(repo.requests.values())).status == "cancelled"
        assert await repo.history("c", 10) == []

    asyncio.run(run())


def test_deadline_before_stream_starts_cleans_up_request(monkeypatch):
    async def run():
        class WaitingModel:
            async def complete(self, messages, tools, on_token):
                await asyncio.sleep(30)

        monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
        repo = MemoryRepo()
        app = create_app(
            repo=repo, domain=object(), llm=WaitingModel(),
            settings=replace(load_settings(), max_request_seconds=0.2, max_parallel=1),
        )
        incoming = asyncio.Queue()
        await incoming.put({
            "type": "http.request",
            "body": json.dumps({"conversation_id": "c", "text": "test"}).encode(),
            "more_body": False,
        })

        async def receive():
            return await incoming.get()

        async def send(message):
            if message["type"] == "http.response.start":
                await asyncio.Event().wait()

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/api/chat", "raw_path": b"/api/chat", "query_string": b"",
            "headers": [(b"authorization", b"Bearer dev-student"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234), "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 3)
        assert not app.state.slots.locked()
        assert next(iter(repo.requests.values())).status == "failed"

    asyncio.run(run())


def test_asgi_disconnect_cancels_running_model_and_releases_slot(monkeypatch):
    async def run():
        cancelled = asyncio.Event()

        class WaitingModel:
            async def complete(self, messages, tools, on_token):
                try:
                    await on_token("начало")
                    await asyncio.sleep(30)
                    return LLMResult(text="начало")
                finally:
                    cancelled.set()

        monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
        repo = MemoryRepo()
        app = create_app(
            repo=repo, domain=object(), llm=WaitingModel(),
            settings=replace(load_settings(), max_request_seconds=5, max_parallel=1),
        )
        incoming = asyncio.Queue()
        await incoming.put({
            "type": "http.request",
            "body": json.dumps({"conversation_id": "c", "text": "test"}).encode(),
            "more_body": False,
        })
        sent = []

        async def receive():
            return await incoming.get()

        async def send(message):
            sent.append(message)
            if b"event: token" in message.get("body", b""):
                await incoming.put({"type": "http.disconnect"})

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/api/chat", "raw_path": b"/api/chat", "query_string": b"",
            "headers": [(b"authorization", b"Bearer dev-student"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234), "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 3)
        assert cancelled.is_set()
        assert not app.state.slots.locked()
        assert all(b"event: done" not in msg.get("body", b"") for msg in sent)
        request = next(iter(repo.requests.values()))
        assert request.status == "cancelled"
        assert await repo.history("c", 10) == []

    asyncio.run(run())


def test_deadline_cancels_model_when_asgi_send_is_blocked(monkeypatch):
    async def run():
        cancelled = asyncio.Event()

        class WaitingModel:
            async def complete(self, messages, tools, on_token):
                try:
                    await on_token("начало")
                    return LLMResult(text="начало")
                finally:
                    cancelled.set()

        monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
        repo = MemoryRepo()
        app = create_app(
            repo=repo, domain=object(), llm=WaitingModel(),
            settings=replace(load_settings(), max_request_seconds=0.2, max_parallel=1),
        )
        incoming = asyncio.Queue()
        await incoming.put({
            "type": "http.request",
            "body": json.dumps({"conversation_id": "c", "text": "test"}).encode(),
            "more_body": False,
        })
        sent = []

        async def receive():
            return await incoming.get()

        async def send(message):
            if b"event: token" in message.get("body", b""):
                await asyncio.Event().wait()
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/api/chat", "raw_path": b"/api/chat", "query_string": b"",
            "headers": [(b"authorization", b"Bearer dev-student"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234), "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 3)
        assert cancelled.is_set()
        assert not app.state.slots.locked()
        assert all(b"event: done" not in msg.get("body", b"") for msg in sent)
        request = next(iter(repo.requests.values()))
        assert request.status == "failed"
        assert await repo.history("c", 10) == []

    asyncio.run(run())


def test_deadline_cancels_tool_before_next_call(monkeypatch):
    calls = []

    class Model:
        async def complete(self, messages, tools, on_token):
            return LLMResult(tool_calls=[
                ToolCall("1", "get_account", {}),
                ToolCall("2", "delete_memory", {"memory_key": "x"}),
            ])

    async def blocked_tool(name, arguments, ctx):
        calls.append(name)
        await asyncio.sleep(30)

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    monkeypatch.setattr(agent, "execute", blocked_tool)
    repo = MemoryRepo()
    app = create_app(
        repo=repo, domain=object(), llm=Model(),
        settings=replace(load_settings(), max_request_seconds=0.2),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", headers={"Authorization": "Bearer dev-student"},
            json={"conversation_id": "c", "text": "test"},
        )
    assert calls == ["get_account"]
    assert "event: error" in response.text
    assert "event: done" not in response.text
    assert next(iter(repo.requests.values())).status == "failed"


def test_deadline_during_finalization_does_not_complete_history(monkeypatch):
    class Model:
        async def complete(self, messages, tools, on_token):
            await on_token("ответ")
            return LLMResult(text="ответ")

    class Repo(MemoryRepo):
        async def finish_request(self, request_id, status, *args):
            if status == "completed":
                await asyncio.sleep(30)
            return await super().finish_request(request_id, status, *args)

    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [0.0])
    repo = Repo()
    app = create_app(
        repo=repo, domain=object(), llm=Model(),
        settings=replace(load_settings(), max_request_seconds=0.2),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", headers={"Authorization": "Bearer dev-student"},
            json={"conversation_id": "c", "text": "test"},
        )
    assert "event: error" in response.text
    assert "event: done" not in response.text
    assert next(iter(repo.requests.values())).status == "failed"
    assert asyncio.run(repo.history("c", 10)) == []
