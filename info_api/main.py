import hmac
import os
import re
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.metrics import instrument
from info_api.auth import DEFAULT_TOKENS, Identity, can_read_ticket, parse_tokens
from info_api.store import IdempotencyConflict, StateStore, UnknownService

app = FastAPI(title="NimbusDesk domain API")

ROOT = Path(__file__).resolve().parents[1]
bearer = HTTPBearer(auto_error=False)


class DomainError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message


class LostWriteResponse(Exception):
    """Создание уже записано, ответ клиенту не отдаем."""


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    service_id: str
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: str = "P3"

    @field_validator("subject", "description")
    @classmethod
    def strip_text(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("пустое значение")
        return text

    @field_validator("priority")
    @classmethod
    def known_priority(cls, value: str) -> str:
        if value not in {"P1", "P2", "P3"}:
            raise ValueError("priority должен быть P1, P2 или P3")
        return value


@app.exception_handler(DomainError)
def domain_error(_request: Request, exc: DomainError) -> JSONResponse:
    return JSONResponse(
        {"error": exc.code, "message": exc.message},
        status_code=exc.status,
    )


@app.exception_handler(LostWriteResponse)
def lost_write(_request: Request, _exc: LostWriteResponse) -> Response:
    return Response(status_code=503, content=b"", headers={"X-Write-Committed": "1"})


def _paths() -> tuple[Path, Path]:
    state = Path(os.environ.get("STATE_PATH", ROOT / "var" / "service_state.json"))
    seed = Path(os.environ.get("SEED_PATH", ROOT / "data" / "service_state.json"))
    return state, seed


def get_store(request: Request) -> StateStore:
    workspace = request.headers.get("x-workspace")
    if workspace:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", workspace):
            raise DomainError(400, "bad_workspace", "Некорректное пространство сценария")
        cache = getattr(request.app.state, "workspace_stores", None)
        if cache is None:
            cache = {}
            request.app.state.workspace_stores = cache
        if workspace not in cache:
            state, seed = _paths()
            cache[workspace] = StateStore(state.parent / "workspaces" / f"{workspace}.json", seed)
        return cache[workspace]
    store = getattr(request.app.state, "store", None)
    if store is None:
        state, seed = _paths()
        store = StateStore(state, seed)
        request.app.state.store = store
    return store


def _user_tokens() -> dict[str, Identity]:
    return parse_tokens(os.environ.get("DOMAIN_TOKENS", DEFAULT_TOKENS))


def require_identity(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Identity:
    if credentials is None:
        raise DomainError(401, "unauthorized", "Нужен заголовок Authorization: Bearer")
    token = credentials.credentials.strip()
    identity = _user_tokens().get(token)
    if identity is None:
        raise DomainError(401, "unauthorized", "Неизвестный токен")
    return identity


def require_write_service(
    x_domain_write_token: Annotated[str | None, Header()] = None,
) -> None:
    expected = os.environ.get("DOMAIN_WRITE_TOKEN", "").strip()
    if not expected or not expected.isascii() or not expected.isprintable() or expected in _user_tokens():
        raise DomainError(503, "domain_write_unavailable", "Сервис записи обращений не настроен")
    if x_domain_write_token is None or not hmac.compare_digest(
        expected.encode("ascii"), x_domain_write_token.encode("utf-8")
    ):
        raise DomainError(403, "service_auth_required", "Запись доступна только сервису подтверждения")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/seed")
def seed(store: StateStore = Depends(get_store)):
    return {"status": store.seed(), "tickets": store.ticket_count()}


@app.get("/account")
def get_account(
    identity: Identity = Depends(require_identity),
    store: StateStore = Depends(get_store),
):
    account = store.account(identity.tenant_id)
    if account is None:
        raise DomainError(404, "not_found", "Организация не найдена")
    return account


@app.get("/services/{service_id}/status")
def get_service_status(
    service_id: str,
    identity: Identity = Depends(require_identity),
    store: StateStore = Depends(get_store),
):
    account = store.account(identity.tenant_id)
    if account is None:
        raise DomainError(404, "not_found", "Организация не найдена")
    try:
        status = store.service_status(service_id, account["region"])
    except UnknownService:
        raise DomainError(404, "unknown_service", "Неизвестный сервис") from None
    if status is None:
        raise DomainError(404, "not_found", "Статус для региона организации не найден")
    return status


@app.get("/tickets")
def list_tickets(
    identity: Identity = Depends(require_identity),
    store: StateStore = Depends(get_store),
):
    return [
        ticket
        for ticket in store.all_tickets()
        if can_read_ticket(identity, ticket)
    ]


@app.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str,
    identity: Identity = Depends(require_identity),
    store: StateStore = Depends(get_store),
):
    ticket = store.ticket(ticket_id)
    if ticket is None or not can_read_ticket(identity, ticket):
        raise DomainError(404, "not_found", "Обращение не найдено")
    return ticket


@app.post("/tickets")
def create_ticket(
    body: TicketCreate,
    identity: Identity = Depends(require_identity),
    _write_service: None = Depends(require_write_service),
    store: StateStore = Depends(get_store),
    idempotency_key: Annotated[str | None, Header()] = None,
    x_test_fault: Annotated[str | None, Header()] = None,
):
    if idempotency_key is None or not idempotency_key.strip():
        raise DomainError(400, "missing_idempotency_key", "Нужен заголовок Idempotency-Key")
    key = idempotency_key.strip()
    if len(key) > 200:
        raise DomainError(400, "invalid_idempotency_key", "Слишком длинный Idempotency-Key")
    try:
        ticket, created = store.create_ticket(
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            service_id=body.service_id,
            subject=body.subject,
            description=body.description,
            priority=body.priority,
            idempotency_key=key,
        )
    except UnknownService:
        raise DomainError(404, "unknown_service", "Неизвестный сервис") from None
    except IdempotencyConflict:
        raise DomainError(
            409,
            "idempotency_conflict",
            "Этот Idempotency-Key уже использован с другим содержимым",
        ) from None
    if x_test_fault == "lost_write_response_once":
        raise LostWriteResponse()
    return {**ticket, "created": created}


instrument(app)
