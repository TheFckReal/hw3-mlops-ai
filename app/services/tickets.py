"""Подтверждение предложения и идемпотентное создание обращения."""

import hashlib


class TicketError(Exception):
    def __init__(self, status_code: int, detail):
        self.status_code = status_code
        self.detail = detail
        super().__init__(str(detail))


class TicketService:
    def __init__(self, repo, domain):
        self.repo = repo
        self.domain = domain

    async def _check_owner(self, proposal_id, user_id, identity, workspace):
        proposal = await self.repo.get_proposal(proposal_id, user_id)
        if proposal is None or proposal["workspace"] != workspace or not await self.repo.conversation_owned(
            proposal["conversation_id"], identity.user_id, identity.tenant_id, workspace
        ):
            raise TicketError(404, "not_found")

    async def revoke(self, proposal_id, user_id, identity, workspace):
        await self._check_owner(proposal_id, user_id, identity, workspace)
        if not await self.repo.revoke_proposal(proposal_id, user_id):
            raise TicketError(409, "proposal_no_longer_open")
        return {"proposal_id": proposal_id, "status": "superseded"}

    async def confirm(self, proposal_id, user_id, identity, token, workspace, client_key, fault=False):
        await self._check_owner(proposal_id, user_id, identity, workspace)
        domain_key = "proposal-v1-" + hashlib.sha256(proposal_id.encode()).hexdigest()
        async with self.repo.confirmation_lock(proposal_id):
            proposal = await self.repo.claim_proposal(proposal_id, user_id, client_key, domain_key)
            if proposal is None:
                raise TicketError(404, "not_found")
            if proposal["status"] == "superseded":
                raise TicketError(409, "stale_proposal")
            if not proposal.get("confirmation_safe"):
                raise TicketError(409, "legacy_proposal_requires_reconciliation")
            if proposal["status"] == "confirmed" and proposal.get("ticket_id"):
                return {"proposal_id": proposal_id, "ticket_id": proposal["ticket_id"], "created": False}
            if proposal["status"] != "confirming" or not proposal.get("domain_idempotency_key"):
                raise TicketError(409, "invalid_proposal_state")

            result = await self.domain.create_ticket(
                token,
                workspace,
                {key: proposal[key] for key in ("service_id", "subject", "description", "priority")},
                proposal["domain_idempotency_key"],
                fault,
            )
            await self.repo.add_span(
                proposal_id, "create_ticket", 0,
                {"ok": result.get("ok", False), "attempts": result.get("attempts", []), "error": result.get("error")},
            )
            if not result.get("ok"):
                raise TicketError(502, result)
            ticket = result["data"]
            await self.repo.mark_proposal(proposal_id, "confirmed", proposal["idempotency_key"], ticket["ticket_id"])
            return {
                "proposal_id": proposal_id,
                "ticket_id": ticket["ticket_id"],
                "created": ticket.get("created", True),
                "attempts": result.get("attempts", []),
            }
