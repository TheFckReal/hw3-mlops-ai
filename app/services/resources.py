"""Создание общих ресурсов приложения."""

import os

import httpx

from app.clients.domain import DomainClient
from app.clients.llm import LiveLLM, ScriptedLLM
from app.storage.postgres_repo import PostgresRepo
from app.services.rag import index_documents, load_knowledge
from app.storage.repo import MemoryRepo
from app.settings import Settings


def build_repo(settings: Settings):
    if os.environ.get("REPO") == "memory" or not os.environ.get("DATABASE_URL"):
        return MemoryRepo(settings=settings)
    return PostgresRepo(os.environ["DATABASE_URL"], settings.embedding_dim, settings=settings)


async def initialize_repo(repo, settings: Settings) -> None:
    if isinstance(repo, MemoryRepo):
        await index_documents(repo, load_knowledge(), settings=settings)
    else:
        await repo.ensure_schema()


def build_domain() -> DomainClient:
    url = os.environ.get("DOMAIN_API_URL", "http://localhost:8454")
    if url == "asgi":
        from info_api.main import app as info_app

        return DomainClient("http://info-api", transport=httpx.ASGITransport(app=info_app))
    return DomainClient(url)


def build_llm(settings: Settings):
    if os.environ.get("LLM_MODE", "live") == "scripted" or not os.environ.get("LLM_API_KEY"):
        return ScriptedLLM()
    return LiveLLM(settings.temperature, settings.max_output_tokens)
