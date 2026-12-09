import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app import seed
from app.clients.embeddings import embed
from app.services import rag, tools
from app.services.hybrid_search import hybrid_top_k
from app.services.rag import index_documents, load_knowledge, split_text
from app.settings import load_settings
from app.storage.repo import MemoryRepo

DOCUMENT = {
    "document_id": "doc", "version": 1, "title": "Title", "text": "Body",
    "scope": "public", "tenant_id": None, "status": "current",
}


async def indexed():
    repo = MemoryRepo()
    await index_documents(repo, load_knowledge())
    return repo


async def search(repo: MemoryRepo, query: str, role: str = "user", tenant: str = "aurora"):
    return await repo.search(await asyncio.to_thread(embed, query), tenant, role, 4)


def test_split_long_text():
    parts = split_text("А. " * 400, size=100)
    assert len(parts) > 1
    assert all(0 < len(part) <= 100 for part in parts)
    unbroken = "А" * 301 + "!"
    parts = split_text(unbroken, size=100)
    assert [len(part) for part in parts] == [100, 100, 100, 2]
    assert "".join(parts) == unbroken
    with pytest.raises(ValueError, match="размер фрагмента"):
        split_text("text", size=0)


def test_current_version_and_access():
    async def run():
        repo = await indexed()
        found = await search(repo, "Лимит размера файла Team 1024 МиБ")
        ids = [hit["document_id"] for hit in found["hits"]]
        assert ids[0] == "upload_limits"
        assert all(hit["version"] == 2 for hit in found["hits"] if hit["document_id"] == "upload_limits")
        assert "512" not in " ".join(hit["text"] for hit in found["hits"])

        hidden = await search(repo, "внутренняя очередь эскалации AURORA-L2")
        assert all(hit["document_id"] != "aurora_operator_note" for hit in hidden["hits"])
        assert hidden["excluded"] == []

        visible = await search(repo, "внутренняя очередь эскалации AURORA-L2", role="operator")
        assert visible["hits"][0]["document_id"] == "aurora_operator_note"

    asyncio.run(run())


def test_search_tool_payload_has_no_private_contents_or_metadata(monkeypatch):
    async def run():
        repo = MemoryRepo()
        settings = replace(load_settings(), embedding_dim=2, min_score=-1)
        monkeypatch.setattr(rag, "embed_many", lambda texts, *args, **kwargs: [[1.0, 0.0] for _ in texts])
        monkeypatch.setattr(tools, "embed", lambda *args, **kwargs: [1.0, 0.0])
        hidden = {
            **DOCUMENT, "document_id": "private-id", "title": "private-title", "text": "private-body",
            "scope": "operator", "tenant_id": "tenant",
        }
        await index_documents(repo, [DOCUMENT, hidden], settings=settings)
        turn = SimpleNamespace(
            repo=repo, settings=settings, identity=SimpleNamespace(tenant_id="tenant", role="user"),
        )
        result = await tools.execute("search_knowledge", {"query": "question"}, turn)
        assert [hit["document_id"] for hit in result["hits"]] == ["doc"]
        model_payload = tools.dump_result(result)
        assert "private-id" not in model_payload
        assert "private-title" not in model_payload
        assert "private-body" not in model_payload

    asyncio.run(run())


def test_reindex_does_not_duplicate_chunks():
    async def run():
        repo = await indexed()
        first = len(repo.chunks)
        version = repo.index_version
        assert await index_documents(repo, load_knowledge()) == version
        assert len(repo.chunks) == first
        assert sum(chunk["active"] for chunk in repo.chunks) < first

    asyncio.run(run())


def test_hybrid_tool_delivers_lexical_match_below_cosine_cutoff(monkeypatch):
    async def run():
        repo = MemoryRepo()
        settings = replace(load_settings(), search_hybrid=True, search_k=1)
        monkeypatch.setattr(tools, "embed", lambda *args, **kwargs: [1.0, 0.0])
        await repo.replace_chunks([
            {**DOCUMENT, "chunk_id": "a", "body": "Векторный результат", "embedding": [1.0, 0.0], "active": True},
            {**DOCUMENT, "chunk_id": "b", "body": "Сбой INC-23", "embedding": [0.0, 1.0], "active": True},
        ], "v1")
        ctx = SimpleNamespace(repo=repo, settings=settings, identity=SimpleNamespace(tenant_id="t", role="user"))
        result = await tools.execute("search_knowledge", {"query": "INC‑23"}, ctx)
        assert result["query"] == "INC‑23"
        assert [hit["chunk_id"] for hit in result["hits"]] == ["b"]
        assert result["ranked_hits"][0]["lexical_match"] is True
        assert "lexical_match" not in result["hits"][0]

    asyncio.run(run())


def test_hybrid_prioritizes_document_found_by_both_rankings():
    dense = [
        {"chunk_id": "dense", "title": "", "text": "Векторный результат"},
        {"chunk_id": "both", "title": "", "text": "Открыт инцидент INC-23"},
        {"chunk_id": "sparse", "title": "", "text": "INC-23"},
    ]
    assert [r["chunk_id"] for r in hybrid_top_k(dense, "INC-23", 2)] == ["both", "sparse"]


def test_index_embeddings_run_off_event_loop_and_replace_is_awaited(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        settings = replace(load_settings(), embedding_dim=2)
        repo = type("Repo", (), {"replace_chunks": AsyncMock()})()

        def fake_embed(texts, dim, *, settings):
            assert texts == ["Title\nBody"]
            assert dim == 2
            assert settings is expected_settings
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError("embedding was not released")
            return [[0.6, 0.8]]

        expected_settings = settings
        monkeypatch.setattr(rag, "embed_many", fake_embed)
        task = asyncio.create_task(index_documents(repo, [DOCUMENT], 2, settings=settings))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            assert not task.done()
        finally:
            release.set()
        version = await task
        repo.replace_chunks.assert_awaited_once()
        chunks, stored_version = repo.replace_chunks.await_args.args
        assert stored_version == version
        assert chunks[0]["embedding"] == [0.6, 0.8]
        assert "embed_text" not in chunks[0]

    asyncio.run(run())


def test_index_embedding_failure_does_not_replace_chunks(monkeypatch):
    repo = type("Repo", (), {"replace_chunks": AsyncMock()})()

    def fail(*args, **kwargs):
        raise ValueError("embedding failed")

    monkeypatch.setattr(rag, "embed_many", fail)
    with pytest.raises(ValueError, match="embedding failed"):
        asyncio.run(index_documents(repo, [DOCUMENT]))
    repo.replace_chunks.assert_not_awaited()


def test_index_fingerprint_includes_documents_and_indexing_parameters(monkeypatch):
    async def run():
        settings = replace(load_settings(), embedding_dim=2)
        repo = MemoryRepo()
        monkeypatch.setattr(rag, "embed_many", lambda texts, dim, **kwargs: [[1.0] * dim for _ in texts])
        another = {**DOCUMENT, "document_id": "other"}
        documents = [DOCUMENT, another]
        original = await index_documents(repo, documents, settings=settings)
        assert await index_documents(repo, list(reversed(documents)), settings=settings) == original
        assert await index_documents(repo, documents, 2, settings=settings) == original
        for field, value in {
            "text": "Changed body", "title": "Changed title", "scope": "tenant",
            "tenant_id": "tenant", "status": "archived",
        }.items():
            changed = [{**DOCUMENT, field: value}, another]
            assert await index_documents(repo, changed, settings=settings) != original
        assert await index_documents(repo, documents, 3, settings=settings) != original
        assert await index_documents(repo, documents, settings=replace(settings, embedder="another")) != original
        assert await index_documents(repo, documents, settings=settings, chunk_size=100) != original

    asyncio.run(run())


def test_index_empty_documents_deactivates_without_embedding(monkeypatch):
    async def run():
        repo = MemoryRepo()
        monkeypatch.setattr(rag, "embed_many", lambda *args, **kwargs: [[1.0, 0.0]])
        previous = await index_documents(repo, [DOCUMENT], 2)
        monkeypatch.setattr(rag, "embed_many", lambda *args, **kwargs: pytest.fail("unexpected embedding"))
        empty = await index_documents(repo, [], 2)
        assert empty != previous
        assert await index_documents(repo, [], 2) == empty
        assert not any(chunk["active"] for chunk in repo.chunks)
        found = await repo.search([1.0, 0.0], "tenant", "user", 4)
        assert found["hits"] == [] and found["index_version"] == empty

    asyncio.run(run())


def test_seed_cli_and_async_entrypoint(monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert seed.main() == 1
    assert "DATABASE_URL не задан" in capsys.readouterr().err

    settings = SimpleNamespace(embedding_dim=2)
    repo = type("Repo", (), {"ensure_schema": AsyncMock()})()
    repo_factory = Mock(return_value=repo)
    index = AsyncMock(return_value="version")
    documents = [{"document_id": "doc"}]
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(seed, "load_settings", lambda: settings)
    monkeypatch.setattr(seed, "PostgresRepo", repo_factory)
    monkeypatch.setattr(seed, "load_knowledge", lambda: documents)
    monkeypatch.setattr(seed, "index_documents", index)
    assert asyncio.run(seed.async_main()) == 0
    repo_factory.assert_called_once_with("postgresql://test", 2, settings=settings)
    repo.ensure_schema.assert_awaited_once()
    index.assert_awaited_once_with(repo, documents, settings=settings)
    assert "index version" in capsys.readouterr().out
