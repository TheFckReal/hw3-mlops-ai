import re
import time
from collections.abc import Awaitable, Callable

from app.clients.llm_types import LLMResult, ToolCall
from app.clients.llm_utils import _estimate, _ms


class ScriptedLLM:
    """Детерминированный стенд для проверок без платного вызова."""

    model = "scripted"

    async def complete(
        self, messages: list[dict], tools: list[dict], on_token: Callable[[str], Awaitable[None]]
    ) -> LLMResult:
        started = time.perf_counter()
        input_tokens = _estimate([messages, tools])
        if any(message["role"] == "tool" for message in messages):
            text = _answer_from(messages)
            ttft = _ms(started)
            await on_token(text)
            return LLMResult(
                text=text,
                input_tokens=input_tokens,
                output_tokens=_estimate(text),
                ttft_ms=ttft,
                latency_ms=_ms(started),
            )
        calls = _plan(messages)
        return LLMResult(
            tool_calls=calls,
            input_tokens=input_tokens,
            output_tokens=_estimate([call.as_message_part() for call in calls]) if calls else 0,
            latency_ms=_ms(started),
            ttft_ms=None,
        )


def _plan(messages: list[dict]) -> list[ToolCall]:
    text = ""
    for message in messages:
        if message["role"] == "user":
            text = message["content"]
    lowered = text.lower()
    calls: list[tuple[str, dict]] = []
    if "подготов" in lowered and "обращен" in lowered:
        service = "search" if "поиск" in lowered else "auth" if "вход" in lowered else "upload"
        calls.append(
            (
                "propose_ticket",
                {
                    "service_id": service,
                    "subject": text.split(":", 1)[-1].strip()[:200] or "Обращение",
                    "description": text[:1000],
                    "priority": "P2" if "медлен" in lowered else "P3",
                },
            )
        )
    elif _ticket_id(text) and any(word in lowered for word in ("открой", "покажи", "статус", "обращен")):
        calls.append(("get_ticket", {"ticket_id": _ticket_id(text)}))
    else:
        if any(word in lowered for word in ("тариф", "подписк", "saml", "sso")):
            calls.append(("get_account", {}))
        if any(word in lowered for word in ("загруз", "вход", "сбой", "работает")):
            if not any(name == "get_account" for name, _ in calls):
                calls.append(("get_account", {}))
            service = "auth" if "вход" in lowered else "search" if "поиск" in lowered else "upload"
            calls.append(("get_service_status", {"service_id": service}))
        needs_search = any(word in lowered for word in ("миб", "файл", "saml", "sso", "лимит", "корзин", "linux", "ссыл"))
        if needs_search or (not calls and "?" in text):
            calls.append(("search_knowledge", {"query": text}))
    if "запомн" in lowered:
        calls = [("save_memory", {"memory_key": "note", "value": text})]
    return [ToolCall(f"call-{index}", name, arguments) for index, (name, arguments) in enumerate(calls[:3])]


def _ticket_id(text: str) -> str:
    match = re.search(r"T\d+", text)
    return match.group(0) if match else ""


def _answer_from(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        if message["role"] == "system" and message["content"].startswith("Память:"):
            parts.append(message["content"])
        if message["role"] == "tool":
            parts.append(message["content"])
    if not parts:
        return "В предоставленных данных нет ответа."
    return "\n".join(parts)
