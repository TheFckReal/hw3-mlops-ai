from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.main import create_app


def test_memory_and_trace_endpoints_await_repository():
    fact = SimpleNamespace(fact_id="fact", version=2, memory_key="style")
    request = SimpleNamespace(
        request_id="request", status="done", config_name="test", prompt_version="v1",
        index_version="index", answer="answer", sources=[],
        tools=[{"name": "get_ticket", "ok": True, "arguments": {"ticket_id": "private"}}],
        error=None, ttft_ms=1,
    )
    repo = SimpleNamespace(
        upsert_fact=AsyncMock(return_value=fact),
        delete_fact=AsyncMock(return_value=fact),
        rebuild_memory=AsyncMock(return_value=1),
        owned_request=AsyncMock(return_value=request),
        spans_for=AsyncMock(return_value=[]),
        llm_calls_for=AsyncMock(return_value=[]),
    )
    app = create_app(repo=repo, domain=object(), llm=object())
    headers = {"Authorization": "Bearer dev-student"}
    with TestClient(app) as client:
        response = client.post(
            "/api/memory", headers=headers, json={"memory_key": "style", "value": "short", "workspace": "team"},
        )
        assert response.json() == {"fact_id": "fact", "version": 2, "memory_key": "style"}
        response = client.request(
            "DELETE", "/api/memory", headers=headers, json={"memory_key": "style", "workspace": "team"},
        )
        assert response.json() == {"fact_id": "fact", "deleted": True, "version": 2}
        assert client.post("/api/memory/rebuild", headers=headers).json() == {"vectors": 1}
        trace = client.get("/api/traces/request", headers=headers).json()
        assert "answer" not in trace["request"]
        assert trace["request"]["tools"] == [{"name": "get_ticket", "ok": True}]
        assert trace["spans"] == []
        request_view = client.get("/api/requests/request", headers=headers).json()
        assert request_view["answer"] == "answer"
        assert request_view["tools"] == request.tools

    owner = 'memory:v2:["aurora", "alice", "team"]'
    repo.upsert_fact.assert_awaited_once_with(owner, "style", "short")
    repo.delete_fact.assert_awaited_once_with(owner, "style")
    repo.rebuild_memory.assert_awaited_once()
    repo.spans_for.assert_awaited_once_with("request")
    repo.llm_calls_for.assert_awaited_once_with("request")
