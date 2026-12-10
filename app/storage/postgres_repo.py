import asyncio
import hashlib
import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.clients.embeddings import embed
from app.services.hybrid_search import hybrid_top_k
from app.storage.repo import (
    ConversationBusy, ConversationForbidden, Fact, IdempotencyMismatch, RequestState, request_attempt_timeout,
)
from app.tracing import export_span

ROOT = Path(__file__).resolve().parents[2]


class PostgresRepo:
    def __init__(self, url: str, dim: int, settings=None):
        self.url = url
        self.dim = dim
        self.settings = settings
        self.index_version = ""

    @asynccontextmanager
    async def _conn(self):
        async with await psycopg.AsyncConnection.connect(self.url, row_factory=dict_row) as conn:
            await register_vector_async(conn)
            yield conn

    async def ensure_schema(self) -> None:
        script = (ROOT / "schema.sql").read_text(encoding="utf-8")
        # vector еще может не существовать до первой миграции.
        async with await psycopg.AsyncConnection.connect(self.url, row_factory=dict_row) as conn:
            await conn.execute(script)
            indexes = await (await conn.execute(
                """SELECT c.relname, i.indisunique, i.indisvalid, i.indisready, i.indnkeyatts,
                          pg_get_indexdef(i.indexrelid, 1, true) AS key1,
                          CASE WHEN i.indnkeyatts >= 2 THEN pg_get_indexdef(i.indexrelid, 2, true) END AS key2,
                          CASE WHEN i.indnkeyatts >= 3 THEN pg_get_indexdef(i.indexrelid, 3, true) END AS key3,
                          pg_get_expr(i.indpred, i.indrelid) AS predicate
                   FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                   WHERE i.indrelid = 'requests'::regclass
                     AND c.relname IN ('requests_idempotency', 'requests_one_running')"""
            )).fetchall()
            expected = {
                "requests_idempotency": (["user_id", "workspace", "idempotency_key"], "idempotency_keyisnotnull"),
                "requests_one_running": (["conversation_id"], "status='running'"),
            }
            if len(indexes) != len(expected):
                raise RuntimeError("отсутствуют индексы защиты запросов")
            for index in indexes:
                keys, predicate = expected[index["relname"]]
                actual_predicate = re.sub(r"[\s()]|::text", "", index["predicate"] or "").lower()
                if (
                    not index["indisunique"] or not index["indisvalid"] or not index["indisready"]
                    or index["indnkeyatts"] != len(keys)
                    or [index[f"key{i}"] for i in range(1, len(keys) + 1)] != keys
                    or actual_predicate != predicate
                ):
                    raise RuntimeError(f"неверный индекс {index['relname']}; требуется миграция")
            row = await (await conn.execute("SELECT index_version FROM chunks LIMIT 1")).fetchone()
            self.index_version = row["index_version"] if row else ""

    async def replace_chunks(self, chunks: list[dict], index_version: str) -> None:
        async with self._conn() as conn:
            # Два полных снимка не должны смешиваться даже на изначально пустой таблице.
            await conn.execute("LOCK TABLE chunks IN SHARE ROW EXCLUSIVE MODE")
            await conn.execute(
                "UPDATE chunks SET active = false, index_version = %s WHERE NOT (chunk_id = ANY(%s::text[]))",
                (index_version, [chunk["chunk_id"] for chunk in chunks]),
            )
            for chunk in chunks:
                await conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, version, ordinal, title, body,
                        scope, tenant_id, active, index_version, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        body = EXCLUDED.body,
                        scope = EXCLUDED.scope,
                        tenant_id = EXCLUDED.tenant_id,
                        active = EXCLUDED.active,
                        index_version = EXCLUDED.index_version,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk["chunk_id"],
                        chunk["document_id"],
                        chunk["version"],
                        chunk["ordinal"],
                        chunk["title"],
                        chunk["body"],
                        chunk["scope"],
                        chunk["tenant_id"],
                        chunk["active"],
                        index_version,
                        chunk["embedding"],
                    ),
                )
        self.index_version = index_version

    async def search(self, vector: list[float], tenant_id: str, role: str, k: int, *, query: str | None = None) -> dict:
        async with self._conn() as conn:
            rows = await (await conn.execute(
                """
                SELECT (SELECT index_version FROM chunks LIMIT 1) AS index_version, hit.*
                FROM (SELECT 1) AS snapshot
                LEFT JOIN LATERAL (
                    SELECT chunk_id, document_id, version, title, body,
                           embedding <=> %s::vector AS distance
                    FROM chunks
                    WHERE active AND (
                        scope = 'public'
                        OR (tenant_id = %s AND (scope = 'tenant' OR (scope = 'operator' AND %s)))
                    )
                    ORDER BY distance, chunk_id
                    LIMIT %s
                ) AS hit ON true
                ORDER BY hit.distance, hit.chunk_id
                """,
                (vector, tenant_id, role == "operator", None if query is not None and k > 0 else max(0, k)),
            )).fetchall()
        hits = [
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "version": row["version"],
                "title": row["title"],
                "score": round(1 - float(row["distance"]), 4),
                "text": row["body"],
            }
            for row in rows
            if row["chunk_id"] is not None
        ]
        return {
            "hits": await asyncio.to_thread(hybrid_top_k, hits, query, k) if query is not None else hits,
            "excluded": [],  # Результат инструмента видит модель; скрытые документы не перечисляем.
            "filters": ["status=current", "scope", "tenant_id", "role"],
            "index_version": rows[0]["index_version"] or self.index_version,
        }

    async def upsert_fact(self, user_id: str, memory_key: str, value: str) -> Fact:
        vector = await asyncio.to_thread(embed, value, self.dim, settings=self.settings)
        async with self._conn() as conn:
            row = await (await conn.execute(
                """
                INSERT INTO memory_facts (fact_id, user_id, memory_key, value, version)
                VALUES (%s, %s, %s, %s, 1)
                ON CONFLICT (user_id, memory_key) DO UPDATE SET
                    value = EXCLUDED.value,
                    version = memory_facts.version + 1,
                    deleted = false,
                    updated_at = now()
                RETURNING fact_id, user_id, memory_key, value, version, deleted
                """,
                (uuid.uuid4().hex, user_id, memory_key, value),
            )).fetchone()
            await conn.execute(
                """
                INSERT INTO memory_vectors (fact_id, user_id, embedding)
                VALUES (%s, %s, %s)
                ON CONFLICT (fact_id) DO UPDATE SET embedding = EXCLUDED.embedding
                """,
                (row["fact_id"], user_id, vector),
            )
        return Fact(**row)

    async def delete_fact(self, user_id: str, memory_key: str) -> Fact | None:
        async with self._conn() as conn:
            row = await (await conn.execute(
                """
                UPDATE memory_facts
                SET deleted = true, version = version + 1, updated_at = now()
                WHERE user_id = %s AND memory_key = %s
                RETURNING fact_id, user_id, memory_key, value, version, deleted
                """,
                (user_id, memory_key),
            )).fetchone()
        return Fact(**row) if row else None

    async def search_memory(self, vector: list[float], user_id: str, k: int) -> tuple[list[Fact], list[dict]]:
        async with self._conn() as conn:
            rows = await (await conn.execute(
                """
                SELECT v.fact_id, f.user_id, f.memory_key, f.value, f.version, f.deleted,
                       1 - (v.embedding <=> %s::vector) AS score
                FROM memory_vectors v
                LEFT JOIN memory_facts f ON f.fact_id = v.fact_id
                WHERE v.user_id = %s
                ORDER BY score DESC, v.fact_id
                LIMIT %s
                """,
                (vector, user_id, k),
            )).fetchall()
        live = []
        rejected = []
        for row in rows:
            if row["memory_key"] and not row["deleted"] and row["user_id"] == user_id:
                live.append(
                    Fact(row["fact_id"], row["user_id"], row["memory_key"], row["value"], row["version"], False)
                )
            else:
                rejected.append(
                    {
                        "fact_id": row["fact_id"],
                        "score": round(float(row["score"]), 4),
                        "reason": "deleted_or_missing",
                    }
                )
        return live, rejected

    async def rebuild_memory(self) -> int:
        async with self._conn() as conn:
            await conn.execute("DELETE FROM memory_vectors")
            rows = await (await conn.execute(
                "SELECT fact_id, user_id, value FROM memory_facts WHERE NOT deleted"
            )).fetchall()
            for row in rows:
                vector = await asyncio.to_thread(embed, row["value"], self.dim, settings=self.settings)
                await conn.execute(
                    "INSERT INTO memory_vectors (fact_id, user_id, embedding) VALUES (%s, %s, %s)",
                    (row["fact_id"], row["user_id"], vector),
                )
        return len(rows)

    async def ensure_conversation(self, conversation_id: str, user_id: str, tenant_id: str, workspace: str = "") -> None:
        async with self._conn() as conn:
            await conn.execute(
                """
                INSERT INTO conversations (conversation_id, user_id, tenant_id, workspace)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (conversation_id) DO NOTHING
                """,
                (conversation_id, user_id, tenant_id, workspace),
            )
            row = await (await conn.execute(
                "SELECT user_id, tenant_id, workspace FROM conversations WHERE conversation_id = %s",
                (conversation_id,),
            )).fetchone()
            if (row["user_id"], row["tenant_id"], row["workspace"]) != (user_id, tenant_id, workspace):
                raise ConversationForbidden()

    async def conversation_owned(self, conversation_id: str, user_id: str, tenant_id: str, workspace: str) -> bool:
        async with self._conn() as conn:
            return await (await conn.execute(
                """SELECT 1 FROM conversations
                   WHERE conversation_id = %s AND user_id = %s AND tenant_id = %s AND workspace = %s""",
                (conversation_id, user_id, tenant_id, workspace),
            )).fetchone() is not None

    async def begin_request(self, state: RequestState) -> RequestState:
        duration = request_attempt_timeout(state, self.settings)
        try:
            async with self._conn() as conn:
                # Сериализуем даже отсутствующую строку ключа, затем диалог.
                if state.idempotency_key is not None:
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (_lock_key("request-key", state.user_id, state.workspace, state.idempotency_key),),
                    )
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(%s)", (_lock_key("conversation", state.conversation_id),)
                )
                await conn.execute(
                    """UPDATE requests
                       SET status = 'failed', error = 'прерван по сроку зависшего запроса',
                           finished_at = statement_timestamp()
                       WHERE status = 'running'
                         AND started_at + attempt_timeout_seconds * interval '1 second' <= statement_timestamp()
                         AND (conversation_id = %s OR
                              (user_id = %s AND workspace = %s AND idempotency_key = %s))""",
                    (state.conversation_id, state.user_id, state.workspace, state.idempotency_key),
                )
                row = None
                if state.idempotency_key is not None:
                    row = await (await conn.execute(
                        """SELECT * FROM requests
                           WHERE user_id = %s AND workspace = %s AND idempotency_key = %s FOR UPDATE""",
                        (state.user_id, state.workspace, state.idempotency_key),
                    )).fetchone()
                    if row:
                        if row["tenant_id"] != state.tenant_id or row["fingerprint"] != state.fingerprint:
                            raise IdempotencyMismatch()
                        if row["status"] == "running":
                            raise ConversationBusy()
                        if row["status"] in {"completed", "limited"}:
                            found = _request_from_row(row)
                            found.replay = True
                            return found
                running = await (await conn.execute(
                    "SELECT 1 FROM requests WHERE conversation_id = %s AND status = 'running'",
                    (state.conversation_id,),
                )).fetchone()
                if running:
                    raise ConversationBusy()
                if row:
                    await conn.execute(
                        "UPDATE requests SET idempotency_key = NULL WHERE request_id = %s",
                        (row["request_id"],),
                    )
                inserted = await (await conn.execute(
                    """INSERT INTO requests (
                           request_id, conversation_id, user_id, tenant_id, workspace, idempotency_key,
                           fingerprint, status, config_name, prompt_version, index_version,
                           started_at, attempt_timeout_seconds
                       ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'running', %s, %s,
                                 COALESCE((SELECT index_version FROM chunks LIMIT 1), %s),
                                 statement_timestamp(), %s)
                       RETURNING index_version""",
                    (state.request_id, state.conversation_id, state.user_id, state.tenant_id,
                     state.workspace, state.idempotency_key, state.fingerprint, state.config_name,
                     state.prompt_version, state.index_version, duration),
                )).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            if exc.diag.constraint_name in {"requests_one_running", "requests_idempotency"}:
                raise ConversationBusy() from exc
            raise
        return replace(state, attempt_timeout_seconds=duration, index_version=inserted["index_version"])

    async def add_message(self, conversation_id: str, request_id: str, role: str, content: str) -> None:
        async with self._conn() as conn:
            await conn.execute(
                """
                INSERT INTO messages (message_id, conversation_id, request_id, role, content)
                SELECT %s, conversation_id, request_id, %s, %s FROM requests
                WHERE request_id = %s AND conversation_id = %s AND status = 'running'
                FOR UPDATE
                """,
                (uuid.uuid4().hex, role, content, request_id, conversation_id),
            )

    async def history(self, conversation_id: str, limit: int, memory_owner: str | None = None) -> list[dict]:
        if limit <= 0:
            return []
        async with self._conn() as conn:
            return (await (await conn.execute(
                """
                SELECT m.role, m.content, m.request_id, m.conversation_id
                FROM messages m
                JOIN requests r ON r.request_id = m.request_id
                JOIN conversations c ON c.conversation_id = m.conversation_id
                WHERE m.conversation_id = %s AND r.conversation_id = c.conversation_id
                  AND r.user_id = c.user_id AND r.tenant_id = c.tenant_id AND r.workspace = c.workspace
                  AND r.status IN ('completed', 'limited')
                  AND r.started_at >= COALESCE(
                      (SELECT max(updated_at) FROM memory_facts WHERE user_id = %s AND version > 1),
                      '-infinity'::timestamptz
                  )
                ORDER BY m.created_at
                """,
                (conversation_id, memory_owner),
            )).fetchall())[-limit:]

    async def finish_request(self, request_id, status, answer, sources, tools, error, ttft_ms) -> bool:
        if status not in {"completed", "limited", "failed", "cancelled"}:
            raise ValueError("недопустимый статус")
        async with self._conn() as conn:
            cursor = await conn.execute(
                """
                UPDATE requests
                SET status = %s, answer = %s, sources = %s, tools = %s, error = %s,
                    ttft_ms = %s, finished_at = now()
                WHERE request_id = %s AND status = 'running'
                """,
                (status, answer, Jsonb(sources), Jsonb(tools), error, ttft_ms, request_id),
            )
            return cursor.rowcount == 1

    async def add_proposal(self, proposal: dict) -> dict:
        async with self._conn() as conn:
            await conn.execute(
                """
                UPDATE proposals SET status = 'superseded'
                WHERE conversation_id = %s AND status = 'open'
                """,
                (proposal["conversation_id"],),
            )
            await conn.execute(
                """
                INSERT INTO proposals (
                    proposal_id, conversation_id, user_id, workspace, service_id,
                    subject, description, priority, status, confirmation_safe
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'open', true)
                """,
                (
                    proposal["proposal_id"],
                    proposal["conversation_id"],
                    proposal["user_id"],
                    proposal["workspace"],
                    proposal["service_id"],
                    proposal["subject"],
                    proposal["description"],
                    proposal["priority"],
                ),
            )
        return proposal

    async def proposals_for(self, conversation_id: str, user_id: str) -> list[dict]:
        async with self._conn() as conn:
            return await (await conn.execute(
                """
                SELECT * FROM proposals
                WHERE conversation_id = %s AND user_id = %s
                ORDER BY created_at
                """,
                (conversation_id, user_id),
            )).fetchall()

    async def get_proposal(self, proposal_id: str, user_id: str) -> dict | None:
        async with self._conn() as conn:
            return await (await conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = %s AND user_id = %s",
                (proposal_id, user_id),
            )).fetchone()

    @asynccontextmanager
    async def confirmation_lock(self, proposal_id: str):
        key = int.from_bytes(hashlib.sha256(("proposal:" + proposal_id).encode()).digest()[:8], "big", signed=True)
        async with self._conn() as conn:
            # Транзакционная блокировка освобождается даже при отмене задачи.
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (key,))
            yield

    async def claim_proposal(self, proposal_id: str, user_id: str, client_key: str, domain_key: str) -> dict | None:
        async with self._conn() as conn:
            row = await (await conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = %s AND user_id = %s FOR UPDATE",
                (proposal_id, user_id),
            )).fetchone()
            if row and row["status"] == "open" and row["confirmation_safe"]:
                row = await (await conn.execute(
                    """UPDATE proposals SET status = 'confirming', idempotency_key = %s,
                       domain_idempotency_key = %s WHERE proposal_id = %s RETURNING *""",
                    (client_key, domain_key, proposal_id),
                )).fetchone()
            return row

    async def revoke_proposal(self, proposal_id: str, user_id: str) -> bool:
        async with self._conn() as conn:
            cursor = await conn.execute(
                """UPDATE proposals SET status = 'superseded'
                   WHERE proposal_id = %s AND user_id = %s AND status IN ('open', 'superseded')""",
                (proposal_id, user_id),
            )
            return cursor.rowcount == 1

    async def mark_proposal(self, proposal_id: str, status: str, idempotency_key: str, ticket_id: str | None) -> None:
        async with self._conn() as conn:
            await conn.execute(
                """
                UPDATE proposals
                SET status = %s, idempotency_key = %s, ticket_id = %s
                WHERE proposal_id = %s
                """,
                (status, idempotency_key, ticket_id, proposal_id),
            )

    async def add_span(self, request_id: str, name: str, duration_ms: float, attributes: dict) -> None:
        export_span(request_id, name, duration_ms, attributes)
        async with self._conn() as conn:
            await conn.execute(
                """
                INSERT INTO spans (span_id, request_id, name, duration_ms, attributes)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (uuid.uuid4().hex, request_id, name, duration_ms, Jsonb(attributes)),
            )

    async def add_llm_call(self, row: dict) -> None:
        async with self._conn() as conn:
            await conn.execute(
                """
                INSERT INTO llm_calls (
                    call_id, request_id, model, prompt_version, input_tokens, output_tokens,
                    latency_ms, ttft_ms, status, attempt, estimated, cost_usd, error
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    uuid.uuid4().hex,
                    row["request_id"],
                    row["model"],
                    row["prompt_version"],
                    row["input_tokens"],
                    row["output_tokens"],
                    row["latency_ms"],
                    row["ttft_ms"],
                    row["status"],
                    row["attempt"],
                    row["estimated"],
                    row["cost_usd"],
                    row.get("error", ""),
                ),
            )

    async def spans_for(self, request_id: str) -> list[dict]:
        async with self._conn() as conn:
            return await (await conn.execute(
                "SELECT name, duration_ms, attributes FROM spans WHERE request_id = %s ORDER BY created_at",
                (request_id,),
            )).fetchall()

    async def llm_calls_for(self, request_id: str) -> list[dict]:
        async with self._conn() as conn:
            return await (await conn.execute(
                "SELECT * FROM llm_calls WHERE request_id = %s ORDER BY attempt",
                (request_id,),
            )).fetchall()

    async def recent_requests(self, limit: int = 50) -> list[RequestState]:
        async with self._conn() as conn:
            rows = await (await conn.execute(
                "SELECT * FROM requests ORDER BY started_at DESC LIMIT %s",
                (limit,),
            )).fetchall()
        return [_request_from_row(row) for row in rows]

    async def get_request(self, request_id: str) -> RequestState | None:
        async with self._conn() as conn:
            row = await (await conn.execute("SELECT * FROM requests WHERE request_id = %s", (request_id,))).fetchone()
        return _request_from_row(row) if row else None

    async def owned_request(self, request_id: str, user_id: str, tenant_id: str) -> RequestState | None:
        async with self._conn() as conn:
            row = await (await conn.execute(
                """SELECT r.* FROM requests r JOIN conversations c ON c.conversation_id = r.conversation_id
                   WHERE r.request_id = %s AND r.user_id = %s AND c.user_id = %s
                     AND c.tenant_id = %s AND r.tenant_id = c.tenant_id AND c.workspace = r.workspace""",
                (request_id, user_id, user_id, tenant_id),
            )).fetchone()
        return _request_from_row(row) if row else None

    async def recent_owned_requests(self, user_id: str, tenant_id: str, limit: int = 50) -> list[RequestState]:
        async with self._conn() as conn:
            rows = await (await conn.execute(
                """SELECT r.* FROM requests r JOIN conversations c ON c.conversation_id = r.conversation_id
                   WHERE r.user_id = %s AND c.user_id = %s AND c.tenant_id = %s
                     AND r.tenant_id = c.tenant_id AND c.workspace = r.workspace
                   ORDER BY r.started_at DESC LIMIT %s""",
                (user_id, user_id, tenant_id, limit),
            )).fetchall()
        return [_request_from_row(row) for row in reversed(rows)]


def _lock_key(*parts: str) -> int:
    data = b"".join(len(part.encode()).to_bytes(4, "big") + part.encode() for part in parts)
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big", signed=True)


def _request_from_row(row: dict) -> RequestState:
    return RequestState(
        request_id=row["request_id"],
        conversation_id=row["conversation_id"],
        user_id=row["user_id"],
        tenant_id=row["tenant_id"],
        workspace=row["workspace"],
        idempotency_key=row["idempotency_key"],
        fingerprint=row["fingerprint"],
        status=row["status"],
        config_name=row["config_name"],
        prompt_version=row["prompt_version"],
        index_version=row["index_version"],
        answer=row["answer"],
        sources=row["sources"] or [],
        tools=row["tools"] or [],
        error=row["error"],
        ttft_ms=row["ttft_ms"],
        attempt_timeout_seconds=row["attempt_timeout_seconds"],
    )
