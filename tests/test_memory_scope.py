import pytest
from fastapi.testclient import TestClient

from app.clients.llm import LLMResult
from app.main import create_app
from app.services import agent
from app.storage.repo import MemoryRepo


@pytest.mark.parametrize("workspace", ["", "scenario"])
def test_memory_is_scoped_by_tenant_in_http_and_chat(monkeypatch, workspace):
    class Model:
        async def complete(self, messages, tools, on_token):
            context = " ".join(message["content"] for message in messages if message["role"] == "system")
            text = "found-marker" if "tenant-memory-marker" in context else "no-marker"
            await on_token(text)
            return LLMResult(text=text)

    monkeypatch.setenv("DOMAIN_TOKENS", "a:same:aurora:user,b:same:borealis:user")
    monkeypatch.setattr(agent, "embed", lambda *args, **kwargs: [1.0])
    monkeypatch.setattr("app.storage.repo.embed", lambda *args, **kwargs: [1.0])
    app = create_app(repo=MemoryRepo(), domain=object(), llm=Model())
    alice = {"Authorization": "Bearer a"}
    boris = {"Authorization": "Bearer b"}
    fact = {"memory_key": "platform", "workspace": workspace}
    with TestClient(app) as client:
        response = client.post("/api/memory", headers=alice, json={**fact, "value": "tenant-memory-marker"})
        assert response.status_code == 200
        assert client.request("DELETE", "/api/memory", json=fact, headers=boris).status_code == 404
        for headers, conversation_id, expected in ((alice, "a", "found-marker"), (boris, "b", "no-marker")):
            response = client.post(
                "/api/chat", headers=headers,
                json={"conversation_id": conversation_id, "text": "platform", "workspace": workspace},
            )
            assert response.status_code == 200
            assert "event: done" in response.text and expected in response.text
