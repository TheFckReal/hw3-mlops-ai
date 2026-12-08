import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.tickets import TicketError, TicketService


def make_services():
    proposal = {
        "workspace": "",
        "conversation_id": "conversation",
        "status": "confirming",
        "confirmation_safe": True,
        "domain_idempotency_key": "domain-key",
        "idempotency_key": "client-key",
        "service_id": "service",
        "subject": "subject",
        "description": "description",
        "priority": "normal",
    }
    lock = asyncio.Lock()

    @asynccontextmanager
    async def confirmation_lock(_proposal_id):
        async with lock:
            yield

    repo = SimpleNamespace(
        get_proposal=AsyncMock(return_value=proposal),
        conversation_owned=AsyncMock(return_value=True),
        confirmation_lock=confirmation_lock,
        claim_proposal=AsyncMock(return_value=proposal),
        add_span=AsyncMock(),
        mark_proposal=AsyncMock(),
    )
    domain = SimpleNamespace(create_ticket=AsyncMock(return_value={
        "ok": True, "data": {"ticket_id": "ticket"}, "attempts": [200],
    }))
    identity = SimpleNamespace(user_id="alice", tenant_id="tenant")
    return repo, domain, identity, lock


def test_confirm_awaits_ticket_creation_and_persists_result():
    async def run():
        repo, domain, identity, _ = make_services()
        result = await TicketService(repo, domain).confirm(
            "proposal", "alice", identity, "token", "", "client-key",
        )
        assert result["ticket_id"] == "ticket"
        domain.create_ticket.assert_awaited_once()
        repo.add_span.assert_awaited_once()
        repo.mark_proposal.assert_awaited_once_with("proposal", "confirmed", "client-key", "ticket")

    asyncio.run(run())


def test_confirm_rejects_forbidden_conversation():
    async def run():
        repo, domain, identity, _ = make_services()
        repo.conversation_owned.return_value = False
        with pytest.raises(TicketError) as error:
            await TicketService(repo, domain).confirm("proposal", "alice", identity, "token", "", "client-key")
        assert error.value.status_code == 404
        repo.claim_proposal.assert_not_awaited()
        domain.create_ticket.assert_not_awaited()

    asyncio.run(run())


def test_cancellation_releases_confirmation_lock():
    async def run():
        repo, domain, identity, lock = make_services()
        started = asyncio.Event()

        async def create_ticket(*args):
            started.set()
            await asyncio.Event().wait()

        domain.create_ticket.side_effect = create_ticket
        task = asyncio.create_task(
            TicketService(repo, domain).confirm("proposal", "alice", identity, "token", "", "client-key")
        )
        await started.wait()
        assert lock.locked()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not lock.locked()
        repo.mark_proposal.assert_not_awaited()

    asyncio.run(run())
