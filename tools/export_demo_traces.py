"""Экспорт четырех трасс с имитатором, без сетевых вызовов модели."""

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from fastapi.testclient import TestClient

from app.clients.domain import DomainClient
from app.clients.llm import ScriptedLLM
from app.main import create_app
from app.services.rag import index_documents, load_knowledge
from app.settings import load_settings
from app.storage.repo import MemoryRepo
from info_api.auth import DEFAULT_TOKENS
from info_api.main import app as info_app

ROOT = Path(__file__).resolve().parents[1]
AUTH = {"Authorization": "Bearer dev-student"}


def chat(client, text, conversation):
    response = client.post("/api/chat", headers=AUTH, json={"conversation_id": conversation, "text": text})
    response.raise_for_status()
    event = None
    for line in response.text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        if event == "done" and line.startswith("data:"):
            return json.loads(line[5:])
    raise RuntimeError(f"Нет done: {response.text}")


def trace(client, result):
    response = client.get(f"/api/traces/{result['request_id']}", headers=AUTH)
    response.raise_for_status()
    return response.json()


def collect(directory):
    os.environ.update({
        "STATE_PATH": str(Path(directory) / "state.json"),
        "SEED_PATH": str(ROOT / "data/service_state.json"),
        "DOMAIN_TOKENS": DEFAULT_TOKENS,
        "DOMAIN_WRITE_TOKEN": "local-demo-service-token",
    })
    settings = load_settings(ROOT / "config/baseline.json")
    repo = MemoryRepo(settings)
    asyncio.run(index_documents(repo, load_knowledge(), settings=settings))
    domain = DomainClient("http://demo", transport=httpx.ASGITransport(app=info_app))
    app = create_app(repo=repo, domain=domain, llm=ScriptedLLM(), settings=settings)
    try:
        with TestClient(app) as client:
            normal = trace(client, chat(client, "Привет!", "normal"))
            multiple = trace(client, chat(client, "Какой у нас тариф и лимит загрузки файла?", "multiple"))
            proposed = chat(client, "Подготовь обращение: медленная загрузка", "ticket")
            proposal_id, = proposed["proposal_ids"]
            confirmed = client.post(
                f"/api/proposals/{proposal_id}/confirm",
                headers={**AUTH, "X-Test-Fault": "lost_write_response_once"},
                json={"idempotency_key": "sample"},
            )
            confirmed.raise_for_status()
            retry = {
                **trace(client, proposed),
                "confirmation": confirmed.json(),
                "confirmation_spans": client.portal.call(repo.spans_for, proposal_id),
            }
        limited_app = create_app(
            repo=repo, domain=domain, llm=ScriptedLLM(), settings=replace(settings, max_steps=1),
        )
        with TestClient(limited_app) as client:
            limited = trace(client, chat(client, "Какой у нас тариф и лимит загрузки файла?", "limited"))
        assert normal["request"]["status"] == "completed"
        assert len(multiple["request"]["tools"]) >= 2
        assert retry["confirmation"]["attempts"] == [503, 200]
        assert limited["request"]["status"] == "limited"
        return {"mode": "scripted", "normal": normal, "multiple_tools": multiple, "write_retry": retry, "limited": limited}
    finally:
        asyncio.run(domain.aclose())


def main():
    with TemporaryDirectory() as directory:
        output = collect(directory)
    target = ROOT / "reports" / "artifacts" / "demo-traces.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
