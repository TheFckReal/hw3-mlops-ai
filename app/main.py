import asyncio
import html
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent, format_sse_event
from pydantic import BaseModel, Field

from app.clients.scripted_llm import ScriptedLLM
from app.metrics import instrument
from app.storage.repo import ConversationBusy, ConversationForbidden, IdempotencyMismatch
from app.services.chat import ChatBusy, ChatDeadlineExceeded
from app.services.deadline import Deadline
from app.services.deadline_middleware import ChatDeadlineMiddleware
from app.services.dependencies import ChatDep, RepoDep, SettingsDep, TicketDep
from app.services.lifecycle import lifespan_for
from app.tracing import TraceMiddleware
from app.services.resources import build_domain, build_llm, build_repo, initialize_repo
from app.services.scope import memory_owner
from app.services.tickets import TicketError
from app.settings import Settings, load_settings
from info_api.auth import DEFAULT_TOKENS, Identity, parse_tokens

ROOT = Path(__file__).resolve().parents[1]

bearer = HTTPBearer(auto_error=False)


def authenticate(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> tuple[Identity, str]:
    if credentials is not None:
        token = credentials.credentials.strip()
        identity = parse_tokens(os.environ.get("DOMAIN_TOKENS", DEFAULT_TOKENS)).get(token)
        if identity is not None:
            return identity, token
    raise HTTPException(status_code=401, detail="unauthorized", headers={"WWW-Authenticate": "Bearer"})


Authenticated = Annotated[tuple[Identity, str], Depends(authenticate)]


class ChatIn(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=4000)
    idempotency_key: str | None = Field(default=None, max_length=200)
    workspace: str | None = None


class MemoryIn(BaseModel):
    memory_key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=1000)
    workspace: str | None = None


class DeleteMemoryIn(BaseModel):
    memory_key: str
    workspace: str | None = None


class ConfirmIn(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=200)
    workspace: str | None = None


async def prepare_chat(body: ChatIn, auth: Authenticated, service: ChatDep, request: Request):
    identity, token = auth
    workspace = _workspace(body.workspace)
    conversation_id = _scoped(workspace, body.conversation_id)
    deadline = Deadline(service.settings.max_request_seconds, started=request.state.received_at)
    try:
        async with asyncio.timeout_at(deadline.end):
            events = await service.start(
                identity, token, workspace, conversation_id, body.text, body.idempotency_key, deadline,
            )
    except ChatBusy:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="busy")
    except (TimeoutError, ChatDeadlineExceeded):
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="request_deadline_exceeded")
    except IdempotencyMismatch:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="idempotency_conflict")
    except ConversationBusy:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="conversation_busy")
    except ConversationForbidden:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")

    try:
        yield events
    finally:
        await events.aclose()


def create_app(repo=None, domain=None, llm=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    owned_domain = domain is None
    owned_repo = repo is None
    domain = domain if domain is not None else build_domain()
    repo = repo if repo is not None else build_repo(settings)
    application = FastAPI(
        title="NimbusDesk mega super duper support agent",
        lifespan=lifespan_for(
            domain if owned_domain else None,
            (lambda: initialize_repo(repo, settings)) if owned_repo else None,
        ),
    )
    application.state.settings = settings
    application.state.repo = repo
    application.state.domain = domain
    application.state.llm = llm if llm is not None else build_llm(settings)
    application.state.slots = asyncio.Semaphore(settings.max_parallel)

    application.add_middleware(ChatDeadlineMiddleware, seconds=settings.max_request_seconds)
    application.add_middleware(TraceMiddleware)

    @application.get("/health")
    def health(settings: SettingsDep):
        error = _postgres_error()
        body = {
            "status": "ok" if error is None else "degraded",
            "postgres": "ok" if error is None else error,
            "config": settings.name,
        }
        if error:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=body)
        return body

    @application.get("/api/config")
    def config_view(settings: SettingsDep, request: Request):
        model = request.app.state.llm
        return {
            "name": settings.name,
            "prompt_version": settings.prompt_version,
            "search_strategy": "hybrid_bm25" if settings.search_hybrid else "dense",
            "search_k": settings.search_k,
            "embedder": settings.embedder,
            "llm_mode": "scripted" if isinstance(model, ScriptedLLM) else "live",
            "llm_model": getattr(model, "model", None),
            "path": settings.path,
        }

    @application.post("/api/chat", responses={200: {"content": {"text/event-stream": {}}}})
    async def chat(events: Annotated[AsyncIterator[dict], Depends(prepare_chat)]):
        async def stream():
            try:
                async for event in events:
                    item = ServerSentEvent(event=event["event"], data=event["data"])
                    yield format_sse_event(event=item.event, data_str=json.dumps(item.data, ensure_ascii=False))
            finally:
                await events.aclose()

        return EventSourceResponse(
            stream(), headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @application.post("/api/memory")
    @application.patch("/api/memory")
    async def save_memory(body: MemoryIn, auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        workspace = _workspace(body.workspace)
        fact = await repo.upsert_fact(memory_owner(identity, workspace), body.memory_key, body.value)
        return {"fact_id": fact.fact_id, "version": fact.version, "memory_key": fact.memory_key}

    @application.delete("/api/memory")
    async def delete_memory(body: DeleteMemoryIn, auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        workspace = _workspace(body.workspace)
        fact = await repo.delete_fact(memory_owner(identity, workspace), body.memory_key)
        if fact is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
        return {"fact_id": fact.fact_id, "deleted": True, "version": fact.version}

    @application.post("/api/memory/rebuild", dependencies=[Depends(authenticate)])
    async def rebuild_memory(repo: RepoDep):
        return {"vectors": await repo.rebuild_memory()}

    @application.get("/api/proposals")
    async def list_proposals(
        conversation_id: str,
        auth: Authenticated,
        repo: RepoDep,
        workspace: str | None = None,
    ):
        identity, _ = auth
        scope = _workspace(workspace)
        if not await repo.conversation_owned(_scoped(scope, conversation_id), identity.user_id, identity.tenant_id, scope):
            return []
        return [
            proposal for proposal in await repo.proposals_for(
                _scoped(scope, conversation_id), _scoped(scope, identity.user_id)
            ) if proposal.get("confirmation_safe")
        ]

    @application.delete("/api/proposals/{proposal_id}")
    async def revoke_proposal(proposal_id: str, auth: Authenticated, service: TicketDep, workspace: str | None = None):
        identity, _ = auth
        scope = _workspace(workspace)
        try:
            return await service.revoke(proposal_id, _scoped(scope, identity.user_id), identity, scope)
        except TicketError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @application.post("/api/proposals/{proposal_id}/confirm")
    async def confirm(
        proposal_id: str,
        body: ConfirmIn,
        request: Request,
        auth: Authenticated,
        service: TicketDep,
    ):
        identity, token = auth
        workspace = _workspace(body.workspace)
        try:
            return await service.confirm(
                proposal_id, _scoped(workspace, identity.user_id), identity, token, workspace,
                body.idempotency_key, request.headers.get("x-test-fault") == "lost_write_response_once",
            )
        except TicketError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @application.get("/api/requests/{request_id}")
    async def request_view(request_id: str, auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        found = await repo.owned_request(request_id, identity.user_id, identity.tenant_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
        return {
            "request_id": found.request_id,
            "status": found.status,
            "config": found.config_name,
            "prompt_version": found.prompt_version,
            "answer": found.answer,
            "sources": found.sources,
            "tools": found.tools,
            "error": found.error,
            "ttft_ms": found.ttft_ms,
        }

    @application.get("/api/traces/{request_id}")
    async def trace_json(request_id: str, auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        found = await repo.owned_request(request_id, identity.user_id, identity.tenant_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
        return {
            "request": _trace_request(found),
            "spans": await repo.spans_for(request_id),
            "llm_calls": await repo.llm_calls_for(request_id),
        }

    @application.get("/traces", response_class=HTMLResponse)
    async def trace_page(auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        rows = []
        for item in reversed(await repo.recent_owned_requests(identity.user_id, identity.tenant_id)):
            rows.append(
                f"<li><a href='/traces/{quote(item.request_id, safe='')}'>{html.escape(item.request_id)}</a> "
                f"{html.escape(item.status)} {html.escape(item.config_name)}</li>"
            )
        return "<html><body><h1>Трассы</h1><ul>" + "".join(rows) + "</ul></body></html>"

    @application.get("/traces/{request_id}", response_class=HTMLResponse)
    async def trace_detail(request_id: str, auth: Authenticated, repo: RepoDep):
        identity, _ = auth
        found = await repo.owned_request(request_id, identity.user_id, identity.tenant_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
        payload = {
            "request": _trace_request(found),
            "spans": await repo.spans_for(request_id),
            "llm_calls": await repo.llm_calls_for(request_id),
        }
        return "<html><body><pre>" + html.escape(json.dumps(payload, ensure_ascii=False, indent=2)) + "</pre></body></html>"

    instrument(application)
    return application


def _workspace(value: str | None) -> str:
    if not value:
        return ""
    import re

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="bad_workspace")
    return value


def _scoped(workspace: str, value: str) -> str:
    return f"{workspace}:{value}" if workspace else value


def _trace_request(state):
    return {
        "request_id": state.request_id,
        "status": state.status,
        "config": state.config_name,
        "prompt_version": state.prompt_version,
        "index_version": state.index_version,
        "sources": state.sources,
        "tools": [
            {key: tool[key] for key in ("name", "ok", "error", "http_status") if key in tool}
            for tool in state.tools
        ],
        "error": state.error,
        "ttft_ms": state.ttft_ms,
    }


def _postgres_error() -> str | None:
    url = os.environ.get("DATABASE_URL")
    if not url:
        return "DATABASE_URL не задан"
    try:
        with psycopg.connect(url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
    except Exception:
        return "недоступен"
    return None


app = create_app()
