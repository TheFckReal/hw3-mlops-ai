import asyncio
import math
import time
import uuid
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace

from app.clients.embeddings import embed
from app.services.hybrid_search import hybrid_top_k
from app.services.rag import can_read_chunk
from app.tracing import export_span

LEGACY_ATTEMPT_TIMEOUT_SECONDS = 60.0
REQUEST_FINALIZATION_GRACE_SECONDS = 4.0


class ConversationBusy(Exception):
    pass


class IdempotencyMismatch(Exception):
    pass


class ConversationForbidden(Exception):
    pass


@dataclass
class RequestState:
    request_id: str
    conversation_id: str
    user_id: str
    workspace: str
    idempotency_key: str | None
    fingerprint: str
    status: str
    config_name: str
    prompt_version: str
    index_version: str
    answer: str = ""
    sources: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    error: str = ""
    ttft_ms: float | None = None
    replay: bool = False
    tenant_id: str | None = None
    attempt_timeout_seconds: float | None = None


def request_attempt_timeout(state: RequestState, settings) -> float:
    seconds = state.attempt_timeout_seconds
    if seconds is None:
        configured = getattr(settings, "max_request_seconds", None)
        seconds = (
            configured + REQUEST_FINALIZATION_GRACE_SECONDS
            if configured is not None else LEGACY_ATTEMPT_TIMEOUT_SECONDS
        )
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("срок попытки должен быть положительным и конечным")
    return seconds


@dataclass
class Fact:
    fact_id: str
    user_id: str
    memory_key: str
    value: str
    version: int
    deleted: bool


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class MemoryRepo:
    """Память процесса для проверок без Postgres. Контракт совпадает с PostgresRepo."""

    def __init__(self, settings=None):
        self.settings = settings
        self._lock = asyncio.Lock()
        self.chunks: list[dict] = []
        self.index_version = ""
        self.facts: dict[str, Fact] = {}
        self.fact_by_key: dict[tuple[str, str], str] = {}
        self.vectors: dict[str, tuple[str, list[float]]] = {}
        self.requests: dict[str, RequestState] = {}
        self.messages: list[dict] = []
        self.proposals: dict[str, dict] = {}
        self.spans: list[dict] = []
        self.llm_calls: list[dict] = []
        self.conversations: dict[str, tuple[str, str, str]] = {}
        self._confirmation_locks: dict[str, asyncio.Lock] = {}
        self._memory_changed_at: dict[str, float] = {}

    async def replace_chunks(self, chunks: list[dict], index_version: str) -> None:
        async with self._lock:
            stored = {
                chunk["chunk_id"]: {**chunk, "active": False, "index_version": index_version}
                for chunk in self.chunks
            }
            for chunk in chunks:
                stored[chunk["chunk_id"]] = {**chunk, "index_version": index_version}
            self.chunks = list(stored.values())
            self.index_version = index_version

    async def search(self, vector: list[float], tenant_id: str, role: str, k: int, *, query: str | None = None) -> dict:
        async with self._lock:
            ranked = sorted(
                (
                    {**chunk, "score": cosine(vector, chunk["embedding"])}
                    for chunk in self.chunks
                    if chunk["active"] and can_read_chunk(chunk, tenant_id, role)
                ),
                key=lambda item: (-item["score"], item["chunk_id"]),
            )
            index_version = self.index_version
        hits = [
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "version": chunk["version"],
                "title": chunk["title"],
                "score": round(chunk["score"], 4),
                "text": chunk["body"],
            }
            for chunk in (ranked[:max(0, k)] if query is None else ranked)
        ]
        return {
            "hits": await asyncio.to_thread(hybrid_top_k, hits, query, k) if query is not None else hits,
            "excluded": [],  # Результат инструмента видит модель; скрытые документы не перечисляем.
            "filters": ["status=current", "scope", "tenant_id", "role"],
            "index_version": index_version,
        }

    async def upsert_fact(self, user_id: str, memory_key: str, value: str) -> Fact:
        vector = await asyncio.to_thread(embed, value, settings=self.settings)
        async with self._lock:
            fact_id = self.fact_by_key.get((user_id, memory_key))
            if fact_id is None:
                fact = Fact(uuid.uuid4().hex, user_id, memory_key, value, 1, False)
                self.fact_by_key[(user_id, memory_key)] = fact.fact_id
            else:
                previous = self.facts[fact_id]
                fact = Fact(previous.fact_id, user_id, memory_key, value, previous.version + 1, False)
                self._memory_changed_at[user_id] = time.monotonic()
            self.facts[fact.fact_id] = fact
            self.vectors[fact.fact_id] = (user_id, vector)
            return fact

    async def delete_fact(self, user_id: str, memory_key: str) -> Fact | None:
        async with self._lock:
            fact_id = self.fact_by_key.get((user_id, memory_key))
            if fact_id is None:
                return None
            fact = self.facts[fact_id]
            deleted = Fact(fact.fact_id, fact.user_id, fact.memory_key, fact.value, fact.version + 1, True)
            self.facts[fact_id] = deleted
            self._memory_changed_at[user_id] = time.monotonic()
            return deleted

    async def search_memory(self, vector: list[float], user_id: str, k: int) -> tuple[list[Fact], list[dict]]:
        async with self._lock:
            ranked = sorted(
                (
                    (fact_id, cosine(vector, embedding))
                    for fact_id, (owner, embedding) in self.vectors.items()
                    if owner == user_id
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:k]
            live = []
            rejected = []
            for fact_id, score in ranked:
                fact = self.facts.get(fact_id)
                if fact and not fact.deleted and fact.user_id == user_id:
                    live.append(fact)
                else:
                    rejected.append({"fact_id": fact_id, "score": round(score, 4), "reason": "deleted_or_missing"})
            return live, rejected

    async def rebuild_memory(self) -> int:
        async with self._lock:
            vectors = {}
            for fact in self.facts.values():
                if not fact.deleted:
                    vector = await asyncio.to_thread(embed, fact.value, settings=self.settings)
                    vectors[fact.fact_id] = (fact.user_id, vector)
            self.vectors = vectors
            return len(self.vectors)

    async def ensure_conversation(self, conversation_id: str, user_id: str, tenant_id: str, workspace: str = "") -> None:
        async with self._lock:
            owner = (user_id, tenant_id, workspace)
            existing = self.conversations.setdefault(conversation_id, owner)
            if existing != owner:
                raise ConversationForbidden()

    async def conversation_owned(self, conversation_id: str, user_id: str, tenant_id: str, workspace: str) -> bool:
        async with self._lock:
            return self.conversations.get(conversation_id) == (user_id, tenant_id, workspace)

    async def begin_request(self, state: RequestState) -> RequestState:
        duration = request_attempt_timeout(state, self.settings)
        async with self._lock:
            now = time.monotonic()
            stale = {
                request.request_id: request
                for request in self.requests.values()
                if request.status == "running"
                and now >= request._expires_at
                and (
                    request.conversation_id == state.conversation_id
                    or (
                        state.idempotency_key is not None
                        and request.user_id == state.user_id
                        and request.workspace == state.workspace
                        and request.idempotency_key == state.idempotency_key
                    )
                )
            }

            def expire_stale():
                for request in stale.values():
                    request.status = "failed"
                    request.error = "прерван по сроку зависшего запроса"

            if state.idempotency_key is not None:
                for request in self.requests.values():
                    if (
                        request.user_id == state.user_id
                        and request.workspace == state.workspace
                        and request.idempotency_key == state.idempotency_key
                    ):
                        if request.tenant_id != state.tenant_id or request.fingerprint != state.fingerprint:
                            raise IdempotencyMismatch()
                        if request.status == "running" and request.request_id not in stale:
                            raise ConversationBusy()
                        if request.status in {"completed", "limited"}:
                            expire_stale()
                            return replace(deepcopy(request), replay=True)
                        break
                else:
                    request = None
            else:
                request = None
            if any(
                request.conversation_id == state.conversation_id and request.status == "running"
                and request.request_id not in stale
                for request in self.requests.values()
            ):
                raise ConversationBusy()
            if state.request_id in self.requests:
                raise ValueError("request_id уже существует")
            stored = replace(
                deepcopy(state), status="running", answer="", sources=[], tools=[],
                error="", ttft_ms=None, replay=False, attempt_timeout_seconds=duration,
            )
            stored._started_at = now
            stored._expires_at = now + duration
            expire_stale()
            if request is not None:
                request.idempotency_key = None
            self.requests[stored.request_id] = stored
            return deepcopy(stored)

    async def add_message(self, conversation_id: str, request_id: str, role: str, content: str) -> None:
        async with self._lock:
            request = self.requests.get(request_id)
            if not request or request.status != "running" or request.conversation_id != conversation_id:
                return
            self.messages.append(
                {
                    "conversation_id": conversation_id,
                    "request_id": request_id,
                    "role": role,
                    "content": content,
                }
            )

    async def history(self, conversation_id: str, limit: int, memory_owner: str | None = None) -> list[dict]:
        async with self._lock:
            changed_at = self._memory_changed_at.get(memory_owner, float("-inf"))
            visible = {
                request.request_id
                for request in self.requests.values()
                if request.status in {"completed", "limited"}
                and getattr(request, "_started_at", float("-inf")) >= changed_at
            }
            rows = [
                message
                for message in self.messages
                if message["conversation_id"] == conversation_id
                and message["request_id"] in visible
                and conversation_id in self.conversations
                and self.requests[message["request_id"]].conversation_id == conversation_id
                and self.requests[message["request_id"]].user_id == self.conversations[conversation_id][0]
                and self.requests[message["request_id"]].tenant_id == self.conversations[conversation_id][1]
                and self.requests[message["request_id"]].workspace == self.conversations[conversation_id][2]
            ]
            return deepcopy(rows[-limit:]) if limit > 0 else []

    async def finish_request(self, request_id: str, status: str, answer: str, sources: list, tools: list, error: str, ttft_ms: float | None) -> bool:
        if status not in {"completed", "limited", "failed", "cancelled"}:
            raise ValueError("недопустимый статус")
        async with self._lock:
            request = self.requests.get(request_id)
            if request is None or request.status != "running":
                return False
            request.status = status
            request.answer = answer
            request.sources = deepcopy(sources)
            request.tools = deepcopy(tools)
            request.error = error
            request.ttft_ms = ttft_ms
            return True

    async def add_proposal(self, proposal: dict) -> dict:
        async with self._lock:
            for item in self.proposals.values():
                if item["conversation_id"] == proposal["conversation_id"] and item["status"] == "open":
                    item["status"] = "superseded"
            self.proposals[proposal["proposal_id"]] = {**proposal, "confirmation_safe": True}
            return proposal

    async def proposals_for(self, conversation_id: str, user_id: str) -> list[dict]:
        async with self._lock:
            return [
                dict(item)
                for item in self.proposals.values()
                if item["conversation_id"] == conversation_id and item["user_id"] == user_id
            ]

    async def get_proposal(self, proposal_id: str, user_id: str) -> dict | None:
        async with self._lock:
            item = self.proposals.get(proposal_id)
            if item is None or item["user_id"] != user_id:
                return None
            return dict(item)

    @asynccontextmanager
    async def confirmation_lock(self, proposal_id: str):
        async with self._lock:
            lock = self._confirmation_locks.setdefault(proposal_id, asyncio.Lock())
        async with lock:
            yield

    async def claim_proposal(self, proposal_id: str, user_id: str, client_key: str, domain_key: str) -> dict | None:
        async with self._lock:
            item = self.proposals.get(proposal_id)
            if item is None or item["user_id"] != user_id:
                return None
            if item["status"] == "open" and item.get("confirmation_safe", False):
                item["status"] = "confirming"
                item["idempotency_key"] = client_key
                item["domain_idempotency_key"] = domain_key
            return dict(item)

    async def revoke_proposal(self, proposal_id: str, user_id: str) -> bool:
        async with self._lock:
            item = self.proposals.get(proposal_id)
            if not item or item["user_id"] != user_id or item["status"] not in {"open", "superseded"}:
                return False
            item["status"] = "superseded"
            return True

    async def mark_proposal(self, proposal_id: str, status: str, idempotency_key: str, ticket_id: str | None) -> None:
        async with self._lock:
            item = self.proposals[proposal_id]
            item["status"] = status
            item["idempotency_key"] = idempotency_key
            item["ticket_id"] = ticket_id

    async def add_span(self, request_id: str, name: str, duration_ms: float, attributes: dict) -> None:
        export_span(request_id, name, duration_ms, attributes)
        async with self._lock:
            self.spans.append(
                {
                    "request_id": request_id,
                    "name": name,
                    "duration_ms": duration_ms,
                    "attributes": attributes,
                }
            )

    async def add_llm_call(self, row: dict) -> None:
        async with self._lock:
            self.llm_calls.append(row)

    async def spans_for(self, request_id: str) -> list[dict]:
        async with self._lock:
            return [dict(span) for span in self.spans if span["request_id"] == request_id]

    async def llm_calls_for(self, request_id: str) -> list[dict]:
        async with self._lock:
            return [dict(row) for row in self.llm_calls if row["request_id"] == request_id]

    async def recent_requests(self, limit: int = 50) -> list[RequestState]:
        async with self._lock:
            return deepcopy(list(self.requests.values())[-limit:]) if limit > 0 else []

    async def get_request(self, request_id: str) -> RequestState | None:
        async with self._lock:
            return deepcopy(self.requests.get(request_id))

    async def owned_request(self, request_id: str, user_id: str, tenant_id: str) -> RequestState | None:
        async with self._lock:
            request = self.requests.get(request_id)
            if request and request.user_id == user_id and request.tenant_id == tenant_id and self.conversations.get(request.conversation_id) == (
                user_id, tenant_id, request.workspace
            ):
                return deepcopy(request)
            return None

    async def recent_owned_requests(self, user_id: str, tenant_id: str, limit: int = 50) -> list[RequestState]:
        async with self._lock:
            return deepcopy([
                request for request in self.requests.values()
                if request.user_id == user_id and request.tenant_id == tenant_id and self.conversations.get(request.conversation_id) == (
                    user_id, tenant_id, request.workspace
                )
            ][-limit:]) if limit > 0 else []
