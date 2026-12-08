"""Зависимости FastAPI. Их можно переопределять через dependency_overrides."""

import asyncio
from typing import Annotated

from fastapi import Depends, Request

from app.clients.domain import DomainClient
from app.clients.llm import LiveLLM, ScriptedLLM
from app.storage.postgres_repo import PostgresRepo
from app.storage.repo import MemoryRepo
from app.services.chat import ChatService
from app.services.tickets import TicketService
from app.settings import Settings


def get_repo(request: Request) -> MemoryRepo | PostgresRepo:
    return request.app.state.repo


def get_domain(request: Request) -> DomainClient:
    return request.app.state.domain


def get_llm(request: Request) -> LiveLLM | ScriptedLLM:
    return request.app.state.llm


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_slots(request: Request) -> asyncio.Semaphore:
    return request.app.state.slots


RepoDep = Annotated[MemoryRepo | PostgresRepo, Depends(get_repo)]
DomainDep = Annotated[DomainClient, Depends(get_domain)]
LLMDep = Annotated[LiveLLM | ScriptedLLM, Depends(get_llm)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
SlotsDep = Annotated[asyncio.Semaphore, Depends(get_slots)]


def get_chat_service(
    repo: RepoDep, domain: DomainDep, llm: LLMDep, settings: SettingsDep, slots: SlotsDep,
) -> ChatService:
    return ChatService(repo, domain, llm, settings, slots)


ChatDep = Annotated[ChatService, Depends(get_chat_service)]


def get_ticket_service(repo: RepoDep, domain: DomainDep) -> TicketService:
    return TicketService(repo, domain)


TicketDep = Annotated[TicketService, Depends(get_ticket_service)]
