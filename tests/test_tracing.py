import asyncio

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import tracing
from app.storage.repo import MemoryRepo


def test_tracing_correlates_children_and_does_not_export_user_content(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_provider", lambda: provider)
    app = FastAPI()
    app.add_middleware(tracing.TraceMiddleware)
    repo = MemoryRepo()

    @app.post("/api/chat")
    async def chat(request: Request):
        body = await request.json()
        await asyncio.create_task(repo.add_span("request-1", "llm", 15, {
            "model": "fixture", "input_tokens": 2, "status": "failed",
            "answer": body["secret"], "arguments": {"query": body["secret"]},
        }))
        return {"ok": True}

    with TestClient(app) as client:
        assert client.post("/api/chat", json={"secret": "private-value"},
                           headers={"Authorization": "Bearer private-token"}).status_code == 200
        child, root = exporter.get_finished_spans()

    assert child.parent.span_id == root.context.span_id
    assert child.context.trace_id == root.context.trace_id
    assert child.name == "agent.llm" and root.name == "POST /api/chat"
    assert child.end_time - child.start_time == 15_000_000
    assert child.status.status_code == tracing.StatusCode.ERROR
    assert child.attributes["model"] == "fixture"
    assert root.attributes["nimbus.request_id"] == child.attributes["nimbus.request_id"] == "request-1"
    assert "private-" not in str([dict(s.attributes) for s in (child, root)])
