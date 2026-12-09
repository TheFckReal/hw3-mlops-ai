import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.clients.domain import DomainClient
from app.services import tools
from info_api.main import ROOT, app

WRITE_TOKEN = "test-domain-write-token"


def test_create_ticket_retries_lost_response_without_duplicate(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("SEED_PATH", str(ROOT / "data" / "service_state.json"))
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)
    monkeypatch.setattr(app.state, "store", None, raising=False)
    body = {"service_id": "upload", "subject": "Проверка", "description": "Потерянный ответ"}

    async def run():
        client = DomainClient("http://test", transport=httpx.ASGITransport(app=app))
        try:
            result = await client.create_ticket("dev-student", "", body, "stable-key", True)
            assert result["ok"]
            assert result["attempts"] == [503, 200]
            assert result["data"]["created"] is False
            again = await client.create_ticket("dev-student", "", body, "stable-key", False)
            assert again["data"]["ticket_id"] == result["data"]["ticket_id"]
            assert again["data"]["created"] is False
            conflict = await client.create_ticket(
                "dev-student", "", {**body, "description": "Изменено"}, "stable-key", False
            )
            assert conflict["status"] == 409
            assert conflict["attempts"] == [409]
        finally:
            await client.aclose()

    asyncio.run(run())
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert len([ticket for ticket in state["tickets"] if ticket["subject"] == body["subject"]]) == 1


def test_create_ticket_retries_timeout_with_same_key_and_body(monkeypatch):
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)
    requests = []

    async def handle(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ReadTimeout("response lost", request=request)
        return httpx.Response(200, json={"ticket_id": "T1", "created": False})

    async def run():
        client = DomainClient("http://test", transport=httpx.MockTransport(handle))
        try:
            result = await client.create_ticket("token", "workspace", {"subject": "test"}, "stable-key", False)
            assert result["attempts"] == [0, 200]
            assert [request.headers["Idempotency-Key"] for request in requests] == ["stable-key"] * 2
            assert [request.headers["X-Workspace"] for request in requests] == ["workspace"] * 2
            assert [request.headers["Authorization"] for request in requests] == ["Bearer token"] * 2
            assert [request.headers["X-Domain-Write-Token"] for request in requests] == [WRITE_TOKEN] * 2
            assert requests[0].content == requests[1].content
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("configured_token", [None, " ", "не ASCII"])
def test_create_ticket_does_not_send_request_without_service_token(monkeypatch, configured_token):
    if configured_token is None:
        monkeypatch.delenv("DOMAIN_WRITE_TOKEN", raising=False)
    else:
        monkeypatch.setenv("DOMAIN_WRITE_TOKEN", configured_token)
    handle = AsyncMock()

    async def run():
        client = DomainClient("http://test", transport=httpx.MockTransport(handle))
        try:
            result = await client.create_ticket("token", "", {}, "stable-key", False)
            assert not result["ok"]
            assert result["error"] == "domain_write_unavailable"
            assert result["attempts"] == []
            handle.assert_not_awaited()
        finally:
            await client.aclose()

    asyncio.run(run())


def test_client_does_not_attach_service_token_to_generic_requests(monkeypatch):
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)

    async def handle(request):
        assert request.headers["Authorization"] == "Bearer token"
        assert "X-Domain-Write-Token" not in request.headers
        return httpx.Response(200, json={})

    async def run():
        client = DomainClient("http://test", transport=httpx.MockTransport(handle))
        try:
            assert (await client.get_json("GET", "/account", "token", ""))["ok"]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_caller_timeout_covers_both_ticket_attempts(monkeypatch):
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)
    calls = 0

    async def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0.02)
            return httpx.Response(503)
        await asyncio.sleep(60)

    async def run():
        client = DomainClient("http://test", transport=httpx.MockTransport(handle))
        try:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.05):
                    await client.create_ticket("token", "", {}, "stable-key", False)
            assert calls == 2
        finally:
            await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["get", "create"])
def test_domain_cancellation_propagates_without_retry(operation, monkeypatch):
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)
    calls = 0

    async def handle(request):
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError

    async def run():
        client = DomainClient("http://test", transport=httpx.MockTransport(handle))
        try:
            with pytest.raises(asyncio.CancelledError):
                if operation == "get":
                    await client.get_json("GET", "/account", "token", "")
                else:
                    await client.create_ticket("token", "", {}, "stable-key", False)
            assert calls == 1
        finally:
            await client.aclose()

    asyncio.run(run())


def test_tools_await_repo_and_domain(monkeypatch):
    monkeypatch.setattr(tools, "embed", lambda query, *, settings: [1.0])
    repo = SimpleNamespace(
        search=AsyncMock(return_value={"hits": [
            {"document_id": "doc", "chunk_id": "doc:1:0", "version": 1, "score": 0.9, "text": "body"},
        ]}),
        upsert_fact=AsyncMock(return_value=SimpleNamespace(fact_id="f", version=1)),
        delete_fact=AsyncMock(return_value=SimpleNamespace(fact_id="f")),
        add_proposal=AsyncMock(),
    )
    domain = SimpleNamespace(get_json=AsyncMock(return_value={"ok": True, "data": {}}))
    ctx = SimpleNamespace(
        repo=repo, domain=domain, token="token", workspace="w", memory_user="scoped-memory", proposal_user="w:alice",
        conversation_id="c", identity=SimpleNamespace(tenant_id="tenant", role="user"),
        settings=SimpleNamespace(search_hybrid=False, search_k=3, min_score=0.5, max_chunks=2),
    )

    async def run():
        found = await tools.execute("search_knowledge", {"query": "q", "user_id": "other"}, ctx)
        assert found["ignored"] == ["user_id"] and found["hits"]
        repo.search.assert_awaited_once_with([1.0], "tenant", "user", 3)
        assert (await tools.execute("get_account", {}, ctx))["ok"]
        domain.get_json.assert_awaited_once()
        assert (await tools.execute("save_memory", {"memory_key": "k", "value": "v"}, ctx))["ok"]
        repo.upsert_fact.assert_awaited_once_with("scoped-memory", "k", "v")
        assert (await tools.execute("delete_memory", {"memory_key": "k"}, ctx))["ok"]
        repo.delete_fact.assert_awaited_once_with("scoped-memory", "k")
        proposal = await tools.execute(
            "propose_ticket", {"service_id": "upload", "subject": "s", "description": "d"}, ctx
        )
        assert proposal["ok"]
        repo.add_proposal.assert_awaited_once()
        assert (await tools.execute("create_ticket", {"proposal_id": "p"}, ctx))["error"] == "confirmation_required"
        repo.search.side_effect = asyncio.CancelledError
        with pytest.raises(asyncio.CancelledError):
            await tools.execute("search_knowledge", {"query": "q"}, ctx)

    asyncio.run(run())
