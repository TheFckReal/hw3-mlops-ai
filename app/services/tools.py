import asyncio
import json
import uuid

from pydantic import BaseModel, Field, ValidationError

from app.clients.embeddings import embed


class SearchArgs(BaseModel):
    query: str = Field(min_length=1)


class ServiceArgs(BaseModel):
    service_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")


class TicketArgs(BaseModel):
    ticket_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")


class ProposalArgs(BaseModel):
    service_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: str = "P3"


class CreateArgs(BaseModel):
    proposal_id: str


class MemoryArgs(BaseModel):
    memory_key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=1000)


class DeleteArgs(BaseModel):
    memory_key: str = Field(min_length=1)


class AccountArgs(BaseModel):
    pass


_TOOLS = {
    "search_knowledge": (SearchArgs, "Найти действующие доступные фрагменты базы знаний"),
    "get_account": (AccountArgs, "Фактический тариф и параметры своей организации"),
    "get_service_status": (ServiceArgs, "Текущий статус сервиса upload, auth или search"),
    "get_ticket": (TicketArgs, "Состояние обращения, которое пользователь имеет право видеть"),
    "propose_ticket": (ProposalArgs, "Подготовить текст обращения без создания"),
    "create_ticket": (CreateArgs, "Создать ранее подтвержденное обращение. Без подтверждения вызов отклоняется."),
    "save_memory": (MemoryArgs, "Явно сохранить факт пользователя"),
    "update_memory": (MemoryArgs, "Изменить ранее сохраненный факт"),
    "delete_memory": (DeleteArgs, "Удалить факт пользователя"),
}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": model.model_json_schema()},
    }
    for name, (model, description) in _TOOLS.items()
]


async def execute(name: str, arguments: dict, ctx) -> dict:
    if not isinstance(arguments, dict):
        return {"ok": False, "error": "invalid_arguments"}
    ignored = sorted(key for key in arguments if key in {"user_id", "tenant_id", "role", "token"})
    clean = {key: value for key, value in arguments.items() if key not in {"user_id", "tenant_id", "role", "token"}}
    if name not in _TOOLS:
        return {"ok": False, "error": "unknown_tool", "ignored": ignored}
    model, _ = _TOOLS[name]
    try:
        parsed = model.model_validate(clean)
    except ValidationError:
        return {"ok": False, "error": "invalid_arguments", "ignored": ignored}
    if name == "search_knowledge":
        query = parsed.query
        vector = await asyncio.to_thread(embed, query, settings=ctx.settings)
        found = await ctx.repo.search(
            vector,
            ctx.identity.tenant_id,
            ctx.identity.role,
            ctx.settings.search_k,
            **({"query": query} if ctx.settings.search_hybrid else {}),
        )
        strong = [
            {key: value for key, value in hit.items() if key != "lexical_match"}
            for hit in found["hits"]
            if hit["score"] >= ctx.settings.min_score or hit.get("lexical_match")
        ]
        payload = {
            **found, "hits": strong[: ctx.settings.max_chunks],
            "ranked_hits": [
                {key: hit[key] for key in ("chunk_id", "document_id", "version", "score", "lexical_match") if key in hit}
                for hit in found["hits"]
            ],
        }
        if not payload["hits"]:
            payload["message"] = "В предоставленных данных нет ответа."
        return {"ok": True, "ignored": ignored, "query": query, **payload}
    if name == "get_account":
        result = await ctx.domain.get_json("GET", "/account", ctx.token, ctx.workspace, timeout=_timeout(ctx))
        return {**result, "ignored": ignored}
    if name == "get_service_status":
        result = await ctx.domain.get_json(
            "GET",
            f"/services/{parsed.service_id}/status",
            ctx.token,
            ctx.workspace,
            timeout=_timeout(ctx),
        )
        return {**result, "ignored": ignored}
    if name == "get_ticket":
        result = await ctx.domain.get_json("GET", f"/tickets/{parsed.ticket_id}", ctx.token, ctx.workspace, timeout=_timeout(ctx))
        return {**result, "ignored": ignored}
    if name in {"save_memory", "update_memory"}:
        fact = await ctx.repo.upsert_fact(ctx.memory_user, parsed.memory_key, parsed.value)
        return {"ok": True, "ignored": ignored, "fact_id": fact.fact_id, "version": fact.version}
    if name == "delete_memory":
        fact = await ctx.repo.delete_fact(ctx.memory_user, parsed.memory_key)
        if fact is None:
            return {"ok": False, "error": "not_found", "ignored": ignored}
        return {"ok": True, "ignored": ignored, "fact_id": fact.fact_id, "deleted": True}
    if name == "propose_ticket":
        if parsed.priority not in {"P1", "P2", "P3"}:
            return {"ok": False, "error": "invalid_arguments", "ignored": ignored}
        proposal = {
            "proposal_id": uuid.uuid4().hex,
            "conversation_id": ctx.conversation_id,
            "user_id": ctx.proposal_user,
            "workspace": ctx.workspace,
            "service_id": parsed.service_id,
            "subject": parsed.subject.strip(),
            "description": parsed.description.strip(),
            "priority": parsed.priority,
            "status": "open",
        }
        await ctx.repo.add_proposal(proposal)
        return {
            "ok": True,
            "ignored": ignored,
            "proposal_id": proposal["proposal_id"],
            "subject": proposal["subject"],
            "status": "open",
            "message": "Обращение подготовлено и еще не создано. Нужно отдельное подтверждение.",
        }
    if name == "create_ticket":
        return {
            "ok": False,
            "error": "confirmation_required",
            "ignored": ignored,
            "message": "Свободный вызов не создает обращение. Нужно подтверждение конкретного предложения.",
        }
    return {"ok": False, "error": "unknown_tool", "ignored": ignored}


def dump_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def _timeout(ctx) -> float:
    deadline = getattr(ctx, "deadline", None)
    return min(10.0, deadline.remaining()) if deadline else 10.0
