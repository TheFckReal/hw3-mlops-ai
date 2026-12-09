import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.storage.postgres_repo import PostgresRepo
from app.storage.repo import ConversationBusy, IdempotencyMismatch, MemoryRepo, RequestState


def state(request_id, key="key", conversation="conversation", fingerprint="fingerprint", timeout=None):
    return RequestState(
        request_id, conversation, "user", "workspace", key, fingerprint, "running",
        "config", "prompt", "index", tenant_id="tenant", attempt_timeout_seconds=timeout,
    )


@asynccontextmanager
async def repository(kind):
    if kind == "memory":
        yield MemoryRepo()
        return

    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = "test_repo_" + uuid.uuid4().hex
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        installed = await (await conn.execute(
            "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
        )).fetchone()
        if not installed:
            pytest.skip("для теста требуется установленное расширение vector")
        await conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        scoped_url = make_conninfo(url, options=f"-c search_path={schema},public")
        repo = PostgresRepo(scoped_url, 384)
        await repo.ensure_schema()
        yield repo
    finally:
        async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
            await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def chunk(document_id, ordinal=0, *, scope="public", tenant=None, active=True, high_score=False):
    vector = ([1.0, 0.0] if high_score else [0.6, 0.8]) + [0.0] * 382
    return {
        "chunk_id": f"{document_id}:1:{ordinal}", "document_id": document_id, "version": 1,
        "ordinal": ordinal, "title": f"title-{document_id}", "body": f"body-{document_id}",
        "scope": scope, "tenant_id": tenant, "active": active, "embedding": vector,
    }


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_search_filters_before_top_k_without_disclosing_hidden_hits(kind):
    async def run():
        async with repository(kind) as repo:
            await repo.replace_chunks([
                *(chunk(f"private-{i}", scope="tenant", tenant="other", high_score=True) for i in range(12)),
                chunk("operator", scope="operator", tenant="tenant", high_score=True),
                chunk("inactive", active=False, high_score=True),
                chunk("unknown", scope="unknown", tenant="tenant", high_score=True),
                chunk("public"),
                chunk("tenant", scope="tenant", tenant="tenant"),
            ], "v1")
            vector = [1.0, 0.0] + [0.0] * 382
            found = await repo.search(vector, "tenant", "user", 2)
            assert [hit["document_id"] for hit in found["hits"]] == ["public", "tenant"]
            assert found["excluded"] == []
            found = await repo.search(vector, "tenant", "operator", 1)
            assert [hit["document_id"] for hit in found["hits"]] == ["operator"]
            assert found["excluded"] == []
            outsider = await repo.search(vector, "outsider", "operator", 2)
            assert [hit["document_id"] for hit in outsider["hits"]] == ["public"]

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_hybrid_search_filters_corpus_and_finds_exact_match(kind):
    async def run():
        async with repository(kind) as repo:
            await repo.replace_chunks([
                chunk("dense", high_score=True),
                {**chunk("exact"), "body": "Открыт инцидент INC-23"},
                {**chunk("foreign", scope="tenant", tenant="other", high_score=True), "body": "INC-23"},
                {**chunk("operator", scope="operator", tenant="tenant", high_score=True), "body": "INC-23"},
                {**chunk("inactive", active=False, high_score=True), "body": "INC-23"},
            ], "v1")
            vector = [1.0, 0.0] + [0.0] * 382
            baseline = await repo.search(vector, "tenant", "user", 1)
            assert [hit["document_id"] for hit in baseline["hits"]] == ["dense"]
            no_match = await repo.search(vector, "tenant", "user", 1, query="nonexistent")
            assert no_match == baseline
            result = await repo.search(vector, "tenant", "user", 1, query="INC‑23")
            assert [hit["document_id"] for hit in result["hits"]] == ["exact"]
            assert result["hits"][0]["lexical_match"] is True
            assert result["index_version"] == "v1" and result["excluded"] == []

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_replace_deactivates_removed_ordinals_inactive_and_empty_index(kind):
    async def run():
        async with repository(kind) as repo:
            vector = [1.0, 0.0] + [0.0] * 382
            await repo.replace_chunks([chunk("doc"), chunk("doc", 1, high_score=True)], "v1")
            initial = await repo.search(vector, "tenant", "user", 4)
            assert [hit["chunk_id"] for hit in initial["hits"]] == ["doc:1:1", "doc:1:0"]
            await repo.replace_chunks([chunk("doc"), chunk("doc", 2, active=False)], "v2")
            shortened = await repo.search(vector, "tenant", "user", 4)
            assert [hit["chunk_id"] for hit in shortened["hits"]] == ["doc:1:0"]
            assert shortened["index_version"] == "v2"
            await repo.replace_chunks([chunk("doc", active=False)], "v3")
            inactive = await repo.search(vector, "tenant", "user", 4)
            assert inactive["hits"] == [] and inactive["index_version"] == "v3"
            await repo.replace_chunks([chunk("doc")], "v4")
            await repo.replace_chunks([], "v5")
            empty = await repo.search(vector, "tenant", "user", 4)
            assert empty["hits"] == [] and empty["index_version"] == "v5"
            if kind == "postgres":
                restarted = PostgresRepo(repo.url, repo.dim)
                await restarted.ensure_schema()
                assert await restarted.search(vector, "tenant", "user", 4) == empty

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_retry_fences_late_writes_and_replay(kind):
    async def run():
        async with repository(kind) as repo:
            await repo.ensure_conversation("conversation", "user", "tenant", "workspace")
            old = await repo.begin_request(state("old"))
            await repo.add_message("conversation", old.request_id, "user", "old")
            assert await repo.finish_request("old", "failed", "", [], [], "failed", None)
            new = await repo.begin_request(state("new"))
            assert new.request_id == "new"
            assert (await repo.get_request("old")).idempotency_key is None
            await repo.add_message("conversation", "new", "user", "new")
            await repo.add_message("conversation", "old", "assistant", "late")
            assert not await repo.finish_request("old", "completed", "late", [], [], "", None)
            assert (await repo.get_request("new")).status == "running"
            await repo.add_message("conversation", "new", "assistant", "answer")
            assert await repo.finish_request("new", "completed", "answer", [], [], "", None)
            assert not await repo.finish_request("new", "failed", "late", [], [], "", None)
            await repo.add_message("conversation", "new", "assistant", "late")
            assert [m["content"] for m in await repo.history("conversation", 10)] == ["new", "answer"]
            replay = await repo.begin_request(state("replay"))
            assert replay.replay and replay.request_id == "new" and replay.answer == "answer"
            with pytest.raises(IdempotencyMismatch):
                await repo.begin_request(state("other", fingerprint="different"))
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_racing_requests_and_retry_transaction(kind):
    async def run():
        async with repository(kind) as repo:
            await repo.ensure_conversation("conversation", "user", "tenant", "workspace")
            results = await asyncio.gather(
                repo.begin_request(state("one")),
                repo.begin_request(state("two")),
                return_exceptions=True,
            )
            accepted = [item for item in results if isinstance(item, RequestState)]
            assert len(accepted) == 1
            assert sum(isinstance(item, ConversationBusy) for item in results) == 1
            winner = accepted[0].request_id
            await repo.finish_request(winner, "failed", "", [], [], "", None)
            # Ошибка вставки не должна потерять или перенести ключ старой попытки.
            with pytest.raises(Exception):
                await repo.begin_request(state(winner))
            assert (await repo.get_request(winner)).idempotency_key == "key"
            again = await repo.begin_request(state("retry"))
            assert again.request_id == "retry"
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
@pytest.mark.parametrize("duration,alive_age,stale_age", [(120, 61, 121), (10, 5, 11), (None, 55, 61)])
def test_stale_attempt_cannot_finish_retry(kind, duration, alive_age, stale_age):
    async def run():
        async with repository(kind) as repo:
            async def age_attempt(age, elapsed):
                if kind == "memory":
                    repo.requests["old"]._expires_at -= age - elapsed
                else:
                    async with repo._conn() as conn:
                        await conn.execute(
                            """UPDATE requests SET started_at = now() - %s * interval '1 second'
                               WHERE request_id = 'old'""",
                            (age,),
                        )

            await repo.ensure_conversation("conversation", "user", "tenant", "workspace")
            await repo.begin_request(state("old", timeout=duration))
            assert (await repo.get_request("old")).attempt_timeout_seconds == (duration or 60)
            await age_attempt(alive_age, 0)
            with pytest.raises(ConversationBusy):
                await repo.begin_request(state("new", timeout=1))
            await age_attempt(stale_age, alive_age)
            await repo.begin_request(state("new", timeout=500))
            assert not await repo.finish_request("old", "completed", "late", [], [], "", None)
            assert (await repo.get_request("old")).status == "failed"
            assert (await repo.get_request("new")).status == "running"
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_attempt_timeout_snapshots_repo_configuration(kind):
    async def run():
        async with repository(kind) as repo:
            repo.settings = SimpleNamespace(max_request_seconds=120)
            old = await repo.begin_request(state("old"))
            assert old.attempt_timeout_seconds == 124
            repo.settings = SimpleNamespace(max_request_seconds=5)
            assert (await repo.get_request("old")).attempt_timeout_seconds == 124
            new = await repo.begin_request(state("new", key="different", conversation="different"))
            assert new.attempt_timeout_seconds == 9

    asyncio.run(run())


def test_memory_cancelled_lock_wait_does_not_mutate():
    async def run():
        repo = MemoryRepo()
        async with repo._lock:
            task = asyncio.create_task(repo.begin_request(state("cancelled")))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert await repo.get_request("cancelled") is None
        await repo.begin_request(state("fresh"))
    asyncio.run(run())


def test_memory_request_snapshots_do_not_mutate_storage():
    async def run():
        repo = MemoryRepo()
        returned = await repo.begin_request(state("first"))
        returned.status = "completed"
        assert (await repo.get_request("first")).status == "running"
        sources = [{"id": "original"}]
        await repo.finish_request("first", "completed", "answer", sources, [], "", None)
        sources[0]["id"] = "changed"
        snapshot = await repo.get_request("first")
        snapshot.sources[0]["id"] = "changed again"
        assert (await repo.get_request("first")).sources == [{"id": "original"}]
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_retry_does_not_bypass_other_running_request(kind):
    async def run():
        async with repository(kind) as repo:
            await repo.begin_request(state("old"))
            await repo.finish_request("old", "failed", "", [], [], "", None)
            await repo.begin_request(state("other", key="other"))
            with pytest.raises(ConversationBusy):
                await repo.begin_request(state("retry"))
            assert (await repo.get_request("old")).idempotency_key == "key"
    asyncio.run(run())


def test_postgres_schema_indexes_and_cancellation():
    async def run():
        async with repository("postgres") as repo:
            await repo.begin_request(state("legacy"))
            async with repo._conn() as conn:
                await conn.execute("ALTER TABLE requests DROP COLUMN attempt_timeout_seconds")
            await repo.ensure_schema()
            assert (await repo.get_request("legacy")).attempt_timeout_seconds == 60
            async with repo._conn() as conn:
                indexes = await (await conn.execute(
                    """SELECT c.relname, i.indisunique, i.indisvalid, pg_get_expr(i.indpred, i.indrelid) AS predicate
                       FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                       WHERE c.relname IN ('requests_idempotency', 'requests_one_running')
                         AND i.indrelid = 'requests'::regclass"""
                )).fetchall()
            assert len(indexes) == 2
            assert all(row["indisunique"] and row["indisvalid"] and row["predicate"] for row in indexes)

            async def waiting():
                async with repo._conn() as conn:
                    await conn.execute("SELECT pg_sleep(30)")

            with pytest.raises(TimeoutError):
                await asyncio.wait_for(waiting(), 0.1)
            await repo.ensure_conversation("c", "u", "t", "w")
    asyncio.run(run())


def test_postgres_rejects_incompatible_existing_index():
    async def run():
        async with repository("postgres") as repo:
            async with repo._conn() as conn:
                await conn.execute("DROP INDEX requests_idempotency")
                await conn.execute("CREATE INDEX requests_idempotency ON requests (idempotency_key)")
            with pytest.raises(RuntimeError, match="неверный индекс"):
                await repo.ensure_schema()
            async with repo._conn() as conn:
                row = await (await conn.execute(
                    "SELECT indisunique FROM pg_index WHERE indexrelid = 'requests_idempotency'::regclass"
                )).fetchone()
                assert not row["indisunique"]
    asyncio.run(run())
