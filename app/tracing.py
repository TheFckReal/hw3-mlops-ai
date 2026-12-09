"""Экспорт безопасных метаданных агента в Jaeger через OTLP."""

import asyncio
import os
import time
from contextvars import ContextVar

from opentelemetry.trace import SpanKind, StatusCode, get_current_span

_active_tracer = ContextVar("active_tracer", default=None)
_OPERATIONS = {"history", "memory", "context", "tool", "search", "llm", "finalize", "stream", "request", "create_ticket"}
_FIELDS = {
    "name", "ok", "status", "step", "attempt", "attempts", "retry", "http_status", "provider_status",
    "model", "prompt_version", "index_version", "k", "search_strategy", "min_score", "excluded_count", "found",
    "input_bytes", "input_tokens", "output_tokens", "estimated", "ttft_ms", "cost_usd", "cost_unavailable_reason",
}


def export_span(request_id, name, duration_ms, attributes):
    tracer = _active_tracer.get()
    if tracer is None or name not in _OPERATIONS:
        return
    fields = {key: value for key, value in attributes.items()
              if key in _FIELDS and type(value) in (str, bool, int, float)}
    if name == "create_ticket":
        fields["write.attempt_statuses"] = tuple(code for code in attributes.get("attempts", []) if type(code) is int)
    id_key = "nimbus.proposal_id" if name == "create_ticket" else "nimbus.request_id"
    fields[id_key] = request_id
    root = get_current_span()
    root.set_attribute(id_key, request_id)
    if name == "request" and isinstance(fields.get("status"), str):
        root.set_attribute("nimbus.status", fields["status"])
        if fields["status"] == "failed":
            root.set_status(StatusCode.ERROR)
    end = time.time_ns()
    span = tracer.start_span(f"agent.{name}", attributes=fields, start_time=end - int(duration_ms * 1_000_000))
    if fields.get("ok") is False or fields.get("status") == "failed":
        span.set_status(StatusCode.ERROR)
    span.end(end_time=end)


def _provider():
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}), shutdown_on_exit=False)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=2)))
    return provider


class TraceMiddleware:
    def __init__(self, app):
        self.app = app
        self.tracer = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            provider = _provider()
            if provider is not None:
                self.tracer = provider.get_tracer(__name__)
            try:
                await self.app(scope, receive, send)
            finally:
                self.tracer = None
                if provider is not None:
                    await asyncio.to_thread(provider.shutdown)
            return

        route = None
        if scope["type"] == "http" and scope["method"] == "POST":
            path = scope["path"]
            if path == "/api/chat":
                route = path
            elif path.startswith("/api/proposals/") and path.endswith("/confirm"):
                route = "/api/proposals/{proposal_id}/confirm"
        if self.tracer is None or route is None:
            await self.app(scope, receive, send)
            return

        with self.tracer.start_as_current_span(
            f"POST {route}", kind=SpanKind.SERVER, attributes={"http.route": route},
            record_exception=False, set_status_on_exception=False,
        ) as span:
            async def capture_status(message):
                if message["type"] == "http.response.start":
                    status = message["status"]
                    span.set_attribute("http.response.status_code", status)
                    if status >= 500:
                        span.set_status(StatusCode.ERROR)
                await send(message)

            token = _active_tracer.set(self.tracer)
            try:
                await self.app(scope, receive, capture_status)
            except Exception:
                span.set_status(StatusCode.ERROR)
                raise
            finally:
                _active_tracer.reset(token)
