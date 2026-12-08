import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import fastembed
import pytest

from app.clients import embeddings
from app import seed
from app.services import agent, resources, tools
from app.services.rag import index_documents
from app.settings import load_settings
from app.storage.repo import MemoryRepo


@pytest.fixture
def fake_models(monkeypatch):
    created = []
    calls = []

    class FakeEmbedding:
        def __init__(self, model_name):
            self.name = model_name
            created.append(model_name)

        def embed(self, texts):
            calls.append((self.name, list(texts)))
            for _ in texts:
                yield [3, 4] if self.name == "model-a" else [0, 0, 2]

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeEmbedding)
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "_model_name", "")
    return created, calls


def test_injected_settings_select_model_and_dimension(fake_models, monkeypatch):
    a = replace(load_settings(), embedder="model-a", embedding_dim=2)
    b = replace(a, embedder="model-b", embedding_dim=3)
    monkeypatch.setattr(embeddings, "load_settings", lambda: pytest.fail("unexpected global settings"))
    assert embeddings.embed("one", settings=a) == [0.6, 0.8]
    assert embeddings.embed("two", settings=a) == [0.6, 0.8]
    assert embeddings.embed("three", settings=b) == [0.0, 0.0, 1.0]
    assert fake_models[0] == ["model-a", "model-b"]
    with pytest.raises(ValueError, match="размерность 3"):
        embeddings.embed("wrong", settings=replace(b, embedding_dim=2))


def test_legacy_defaults_and_dim_override(fake_models, monkeypatch):
    settings = replace(load_settings(), embedder="model-a", embedding_dim=3)
    monkeypatch.setattr(embeddings, "load_settings", lambda: settings)
    assert embeddings.embed_many([]) == []
    assert embeddings.embed("one", 2) == [0.6, 0.8]
    with pytest.raises(ValueError, match="размерность 2"):
        embeddings.embed("one")
    embeddings.warmup(settings=replace(settings, embedding_dim=2))


def test_concurrent_models_do_not_cross_contaminate(fake_models):
    a = replace(load_settings(), embedder="model-a", embedding_dim=2)
    b = replace(a, embedder="model-b", embedding_dim=3)
    settings_list = [a, b] * 20
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: embeddings.embed("text", settings=s), settings_list))
    assert results == [[0.6, 0.8], [0.0, 0.0, 1.0]] * 20


def test_index_agent_and_search_use_injected_settings(fake_models, monkeypatch):
    settings = replace(load_settings(), embedder="model-a", embedding_dim=2, min_score=-1)
    monkeypatch.setattr(embeddings, "load_settings", lambda: pytest.fail("unexpected global settings"))
    repo = MemoryRepo()
    document = {
        "document_id": "doc", "version": 1, "title": "title", "text": "body",
        "scope": "public", "tenant_id": None, "status": "current",
    }
    turn = SimpleNamespace(
        repo=repo, settings=settings, text="question", memory_user="alice",
        state=SimpleNamespace(request_id="r"), conversation_id="c",
        identity=SimpleNamespace(tenant_id="tenant", role="user"),
    )
    async def run():
        await index_documents(repo, [document], settings=settings)
        await agent._PromptContext(turn).load()
        return await tools.execute("search_knowledge", {"query": "question"}, turn)

    result = asyncio.run(run())
    assert result["hits"][0]["document_id"] == "doc"
    assert fake_models[1] == [
        ("model-a", ["title\nbody"]), ("model-a", ["question"]), ("model-a", ["question"])
    ]


def test_build_repo_passes_settings_to_index(fake_models, monkeypatch):
    settings = replace(load_settings(), embedder="model-a", embedding_dim=2)
    monkeypatch.setattr(embeddings, "load_settings", lambda: pytest.fail("unexpected global settings"))
    monkeypatch.setenv("REPO", "memory")
    repo = resources.build_repo(settings)
    asyncio.run(resources.initialize_repo(repo, settings))
    assert repo.chunks
    assert all(len(chunk["embedding"]) == 2 for chunk in repo.chunks)


def test_seed_passes_settings_to_index(fake_models, monkeypatch):
    settings = replace(load_settings(), embedder="model-a", embedding_dim=2)
    repo = MemoryRepo()
    async def ensure_schema():
        pass

    repo.ensure_schema = ensure_schema
    monkeypatch.setenv("DATABASE_URL", "unused")
    monkeypatch.setattr(seed, "load_settings", lambda: settings)
    monkeypatch.setattr(seed, "PostgresRepo", lambda url, dim, settings: repo)
    monkeypatch.setattr(embeddings, "load_settings", lambda: pytest.fail("unexpected global settings"))
    assert seed.main() == 0
    assert repo.chunks
    assert all(len(chunk["embedding"]) == 2 for chunk in repo.chunks)


def test_memory_writes_and_rebuild_use_injected_settings(fake_models, monkeypatch):
    settings = replace(load_settings(), embedder="model-a", embedding_dim=2)
    monkeypatch.setattr(embeddings, "load_settings", lambda: pytest.fail("unexpected global settings"))
    repo = MemoryRepo(settings=settings)
    async def run():
        fact = await repo.upsert_fact("alice", "style", "short")
        assert repo.vectors[fact.fact_id][1] == [0.6, 0.8]
        await repo.rebuild_memory()
        assert repo.vectors[fact.fact_id][1] == [0.6, 0.8]

    asyncio.run(run())
