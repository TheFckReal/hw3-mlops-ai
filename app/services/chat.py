"""Подготовка запроса к агенту и ограничение параллелизма."""

import asyncio
import hashlib
import uuid

from app.services.agent import TurnInput, iter_events
from app.services.deadline import Deadline
from app.storage.repo import RequestState
from app.settings import Settings
from info_api.auth import Identity


class ChatBusy(Exception):
    pass


class ChatDeadlineExceeded(Exception):
    pass


class ChatService:
    def __init__(self, repo, domain, llm, settings: Settings, slots: asyncio.Semaphore):
        self.repo = repo
        self.domain = domain
        self.llm = llm
        self.settings = settings
        self.slots = slots

    async def start(
        self,
        identity: Identity,
        token: str,
        workspace: str,
        conversation_id: str,
        text: str,
        idempotency_key: str | None,
        deadline: Deadline | None = None,
    ):
        deadline = deadline or Deadline(self.settings.max_request_seconds)
        if self.slots.locked():
            raise ChatBusy()
        await self.slots.acquire()
        try:
            await self.repo.ensure_conversation(conversation_id, identity.user_id, identity.tenant_id, workspace)
            state = await self.repo.begin_request(RequestState(
                request_id=uuid.uuid4().hex,
                conversation_id=conversation_id,
                user_id=identity.user_id,
                tenant_id=identity.tenant_id,
                workspace=workspace,
                idempotency_key=idempotency_key,
                fingerprint=hashlib.sha256(f"{workspace}|{conversation_id}|{text}".encode()).hexdigest(),
                status="running",
                config_name=self.settings.name,
                prompt_version=self.settings.prompt_version,
                index_version=self.repo.index_version,
                attempt_timeout_seconds=max(0.001, deadline.remaining()) + 2,
            ))
            if deadline.expired():
                if not state.replay:
                    await self.repo.finish_request(
                        state.request_id, "failed", "", [], [], "исчерпан срок запроса", None
                    )
                raise ChatDeadlineExceeded()
            turn = TurnInput(
                repo=self.repo,
                domain=self.domain,
                llm=self.llm,
                settings=self.settings,
                identity=identity,
                token=token,
                workspace=workspace,
                conversation_id=conversation_id,
                text=text,
                state=state,
                deadline=deadline,
            )
            return iter_events(turn, on_finished=self.slots.release)
        except BaseException:
            self.slots.release()
            raise
