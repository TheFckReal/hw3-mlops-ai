import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass

from app.clients.embeddings import embed
from app.clients.llm import LLMResult, LiveLLM
from app.clients.llm_utils import _ms, wire_size
from app.services.deadline import Deadline
from app.services.scope import memory_owner
from app.storage.repo import RequestState
from app.services.tools import TOOL_SCHEMAS, dump_result, execute

_TOOL_NAMES = {tool["function"]["name"] for tool in TOOL_SCHEMAS}
_IGNORED_ARGS = {"user_id", "tenant_id", "role", "token"}
_TOOL_ERRORS = {
    "invalid_arguments", "unknown_tool", "domain_unavailable", "confirmation_required", "not_found",
    "forbidden", "unauthorized", "invalid_service", "http_error",
}


@dataclass
class TurnInput:
    repo: object
    domain: object
    llm: object
    settings: object
    identity: object
    token: str
    workspace: str
    conversation_id: str
    text: str
    state: RequestState
    deadline: Deadline | None = None

    @property
    def memory_user(self):
        return memory_owner(self.identity, self.workspace)

    @property
    def proposal_user(self):
        user = self.identity.user_id
        return f"{self.workspace}:{user}" if self.workspace else user


def iter_events(turn: TurnInput, on_finished=None):
    events: asyncio.Queue = asyncio.Queue(maxsize=1)
    deadline = turn.deadline or Deadline(turn.settings.max_request_seconds)
    worker_started = False

    async def publish(event):
        delivered = asyncio.get_running_loop().create_future()
        await events.put((event, delivered))
        await delivered

    async def worker():
        nonlocal worker_started
        worker_started = True
        try:
            async with asyncio.timeout_at(deadline.end):
                await _run(turn, publish, deadline)
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            try:
                async with asyncio.timeout_at(deadline.end):
                    await publish({"event": "error", "data": {"message": type(exc).__name__}})
            except TimeoutError:
                pass
    task = asyncio.create_task(worker())
    if on_finished:
        task.add_done_callback(lambda _: on_finished())

    async def stream():
        try:
            while True:
                if task.done() and events.empty():
                    if deadline.expired():
                        yield {"event": "error", "data": {
                            "request_id": turn.state.request_id,
                            "status": "failed",
                            "error": "request_deadline_exceeded",
                            "message": "исчерпан срок запроса",
                        }}
                    return
                get_event = asyncio.create_task(events.get())
                try:
                    done, _ = await asyncio.wait(
                        {task, get_event}, timeout=deadline.remaining(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if get_event in done and not deadline.expired():
                        event, delivered = get_event.result()
                        yield event
                        if not delivered.done():
                            delivered.set_result(None)
                    elif deadline.expired():
                        yield {"event": "error", "data": {
                            "request_id": turn.state.request_id,
                            "status": "failed",
                            "error": "request_deadline_exceeded",
                            "message": "исчерпан срок запроса",
                        }}
                        return
                finally:
                    if not get_event.done():
                        get_event.cancel()
                    await asyncio.gather(get_event, return_exceptions=True)
        finally:
            if not task.done() and not task.cancelling():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    class EventStream:
        def __init__(self):
            self.iterator = stream()
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await anext(self.iterator)

        async def aclose(self):
            if self.closed:
                return
            self.closed = True
            try:
                await self.iterator.aclose()
            finally:
                if not task.done() and not task.cancelling():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if not worker_started and not turn.state.replay:
                    status, error = (
                        ("failed", "исчерпан срок запроса") if deadline.expired()
                        else ("cancelled", "запрос отменен")
                    )
                    async with asyncio.timeout(2):
                        await turn.repo.finish_request(turn.state.request_id, status, "", [], [], error, None)

    return EventStream()


async def _run(turn: TurnInput, emit, deadline: Deadline) -> None:
    started = deadline.started
    state = turn.state
    if deadline.expired():
        if not state.replay:
            await turn.repo.finish_request(state.request_id, "failed", "", [], [], "исчерпан срок запроса", None)
        return
    if state.replay:
        await emit({"event": "token", "data": {"text": state.answer}})
        await emit({"event": "done", "data": _done(state, replay=True)})
        return

    answer = []
    tools_used = []
    sources = []
    proposals = []
    ttft = None
    status = "failed"
    error = ""
    ready = False
    usage = {"attempts": 0, "output_tokens_reserved": 0, "input_tokens": 0, "output_tokens": 0}
    repeat = Counter()
    stream_started = stream_last = None

    async def on_token(text: str) -> None:
        nonlocal ttft, stream_started, stream_last
        if not text or deadline.expired():
            return
        if ttft is None and text.strip():
            stream_started = time.perf_counter()
            ttft = round((asyncio.get_running_loop().time() - started) * 1000, 2)
        answer.append(text)
        await emit({"event": "token", "data": {"text": text}})
        stream_last = time.perf_counter()

    try:
        await turn.repo.add_message(turn.conversation_id, state.request_id, "user", turn.text)
        context = _PromptContext(turn)
        memory_span = None
        for step in range(turn.settings.max_steps):
            if deadline.expired():
                status, error = "failed", "исчерпан срок запроса"
                break
            calls_left = turn.settings.max_llm_calls - usage["attempts"]
            if calls_left <= 0:
                status, error = "limited", "исчерпан лимит обращений к модели"
                break
            output_left = turn.settings.max_request_output_tokens - usage["output_tokens_reserved"]
            if output_left <= 0:
                status, error = "limited", "исчерпан бюджет вывода модели на запрос"
                break
            required_bytes = wire_size([context.required, TOOL_SCHEMAS])
            if required_bytes > context.limit:
                await turn.repo.add_span(state.request_id, "context", 0, {
                    "step": step + 1, "input_bytes": required_bytes,
                    "input_limit_bytes": context.limit, "status": "limited",
                })
                status, error = "limited", "исчерпан лимит входа модели"
                break
            if step == 0:
                memory_span = await context.load()
            prepared = context.prepare()
            if prepared is None:
                status, error = "limited", "исчерпан лимит входа модели"
                break
            messages, snapshot, selected_sources, context_duration = prepared
            sources = list({hit["chunk_id"]: hit for hit in [*sources, *selected_sources]}.values())
            if memory_span is not None:
                duration, attributes = memory_span
                await turn.repo.add_span(state.request_id, "memory", duration, {
                    **attributes, "used": snapshot["memory"],
                })
                memory_span = None
            await turn.repo.add_span(state.request_id, "context", context_duration, {"step": step + 1, **snapshot})
            output_limit = min(
                turn.settings.max_output_tokens, output_left,
                turn.llm.max_output_tokens if isinstance(turn.llm, LiveLLM) else output_left,
            )
            max_attempts = min(calls_left, output_left // output_limit, turn.settings.max_llm_attempts_per_call)
            result = await _complete(turn, messages, on_token, step + 1, output_limit, max_attempts, usage)
            if result.status == "cancelled" or deadline.expired():
                status, error = ("failed", "исчерпан срок запроса") if deadline.expired() else ("cancelled", "запрос отменен")
                break
            if result.status == "limited":
                status, error = "limited", "исчерпан лимит вывода модели"
                break
            if result.status == "failed":
                status = "failed"
                error = result.error if isinstance(turn.llm, LiveLLM) and result.error else "ошибка модели"
                break
            if not result.tool_calls:
                status = "completed"
                break
            # Не запускаем действий, если даже минимальный ответ инструмента
            # не поместится в следующий корректный протокольный раунд.
            if not context.add_round(result):
                status, error = "limited", "исчерпан лимит входа модели"
                break
            for call in result.tool_calls:
                if deadline.expired():
                    status, error = "failed", "исчерпан срок запроса"
                    break
                if len(tools_used) >= turn.settings.max_tool_calls:
                    status = "limited"
                    error = "исчерпан лимит инструментов"
                    break
                key = _repeat_key(call)
                if repeat[key] >= turn.settings.max_repeated_tool_calls:
                    status, error = "limited", "исчерпан лимит повторов инструмента"
                    break
                repeat[key] += 1
                if call.name == "search_knowledge":
                    await emit({"event": "status", "data": {"phase": "retrieval_started"}})
                outcome, tool_status = await _execute(turn, call)
                tools_used.append({**tool_status, "arguments": call.arguments})
                if deadline.expired():
                    status, error = "failed", "исчерпан срок запроса"
                    break
                if call.name == "propose_ticket" and outcome.get("ok"):
                    proposals.append(outcome["proposal_id"])
                context.outcomes.append((call.name, outcome))
            if status == "limited" or deadline.expired():
                break
        else:
            status = "limited"
            error = "исчерпан лимит шагов"
        if status == "completed" and not any(part.strip() for part in answer):
            await on_token("В предоставленных данных нет ответа.")
        if status in {"completed", "limited"}:
            history_answer = "".join(answer)
            if status == "limited":
                history_answer = f"Запрос остановлен: {error}."
                await on_token(f"\n{history_answer}")
            await turn.repo.add_message(turn.conversation_id, state.request_id, "assistant", history_answer)
        ready = True
    except asyncio.CancelledError:
        status, error = ("failed", "исчерпан срок запроса") if deadline.expired() else ("cancelled", "запрос отменен")
        raise
    except Exception as exc:
        status = "failed"
        error = type(exc).__name__
        await emit({"event": "error", "data": {"message": error}})
    finally:
        if deadline.expired():
            status, error = "failed", "исчерпан срок запроса"
        try:
            async with asyncio.timeout(2):
                finish_started = time.perf_counter()
                saved = await turn.repo.finish_request(
                    state.request_id, status, "".join(answer), sources, tools_used, error, ttft
                )
                if saved is False:
                    raise RuntimeError("request_no_longer_running")
                await turn.repo.add_span(state.request_id, "finalize", _ms(finish_started), {"status": status})
                stream_duration = (
                    round(((stream_last or time.perf_counter()) - stream_started) * 1000, 2)
                    if stream_started is not None else 0
                )
                await turn.repo.add_span(state.request_id, "stream", stream_duration, {
                    "ttft_ms": ttft, "fragments": len(answer),
                })
                await turn.repo.add_span(
                    state.request_id, "request",
                    round((asyncio.get_running_loop().time() - started) * 1000, 2),
                    {"status": status, "ttft_ms": ttft, **usage},
                )
        except asyncio.CancelledError:
            status, error = ("failed", "исчерпан срок запроса") if deadline.expired() else ("cancelled", "запрос отменен")
            try:
                async with asyncio.timeout(2):
                    await turn.repo.finish_request(state.request_id, status, "".join(answer), sources, tools_used, error, ttft)
            except TimeoutError:
                pass
            raise
        except TimeoutError:
            raise RuntimeError("request_finalization_timeout") from None
    if ready:
        await emit({"event": "done", "data": _done(state, status, "".join(answer), sources, proposals, error)})


class _PromptContext:
    def __init__(self, turn):
        self.turn = turn
        self.required = [
            {"role": "system", "content": turn.settings.prompt},
            {"role": "user", "content": turn.text},
        ]
        self.limit = turn.settings.max_input_bytes
        self.memory, self.history, self.outcomes = [], [], []

    def fits(self, messages):
        return wire_size([messages, TOOL_SCHEMAS]) <= self.limit

    async def load(self):
        turn = self.turn
        started = time.perf_counter()
        vector = await asyncio.to_thread(embed, turn.text, settings=turn.settings)
        self.memory, rejected = await turn.repo.search_memory(vector, turn.memory_user, turn.settings.max_memory)
        memory_span = (_ms(started), {
            "candidates": [_fact_ref(fact) for fact in self.memory],
            "rejected": [{key: item[key] for key in ("fact_id", "score", "reason") if key in item}
                         for item in rejected],
        })
        started = time.perf_counter()
        # Реплики до изменения памяти могут содержать прежнее значение факта.
        self.history = await turn.repo.history(turn.conversation_id, turn.settings.max_history, turn.memory_user)
        await turn.repo.add_span(turn.state.request_id, "history", _ms(started), {"found": len(self.history)})
        return memory_span

    def add_round(self, result):
        assistant = {"role": "assistant", "content": "", "tool_calls": [
            call.as_message_part() for call in result.tool_calls
        ]}
        tools = [
            {"role": "tool", "tool_call_id": call.call_id, "content": '{"omitted":true}'}
            for call in result.tool_calls
        ]
        self.required.extend([assistant, *tools])
        return self.fits(self.required)

    def prepare(self):
        # Сначала протокол текущего раунда, затем результаты инструментов
        # (свежие раньше старых), память и непрерывный хвост истории.
        started = time.perf_counter()
        messages = [dict(message) for message in self.required]
        if not self.fits(messages):
            return None
        tool_messages = [message for message in messages if message["role"] == "tool"]
        results, sources = [], []
        for message, (name, outcome) in reversed(list(zip(tool_messages, self.outcomes, strict=True))):
            if name == "search_knowledge" and "hits" in outcome:
                # Ни чужие исключенные документы, ни исходный запрос модели не нужны.
                payload = {key: value for key, value in outcome.items()
                           if key not in {"excluded", "query", "hits", "ranked_hits", "index_version"}}
                hits = []
                included = self.include(messages, message, {**payload, "hits": hits})
                if included:
                    for hit in outcome["hits"]:
                        if not self.include(messages, message, {**payload, "hits": [*hits, hit]}):
                            break
                        hits.append(hit)
                refs = [_chunk_ref(hit) for hit in hits]
                sources[0:0] = refs
                results.append({
                    "name": name, "chunks": refs, "index_version": outcome.get("index_version"),
                    "omitted": not included or len(hits) < len(outcome["hits"]),
                })
            else:
                results.append({"name": _tool_name(name), "omitted": not self.include(messages, message, outcome)})

        used, memory_lines = [], []
        memory = {"role": "system", "content": "Память:\n"}
        messages.insert(1, memory)
        for fact in self.memory:
            line = f"- {fact.memory_key}: {fact.value}"
            memory["content"] = "Память:\n" + "\n".join([*memory_lines, line])
            if not self.fits(messages):
                memory["content"] = "Память:\n" + "\n".join(memory_lines)
                break
            memory_lines.append(line)
            used.append(_fact_ref(fact))
        if not used:
            messages.pop(1)

        history = []
        at = 1 + bool(used)
        for item in reversed(self.history):
            entry = {"role": item["role"], "content": item["content"]}
            messages.insert(at, entry)
            if not self.fits(messages):
                messages.pop(at)
                break
            history.append({"request_id": item.get("request_id"), "role": entry["role"]})
        snapshot = {
            "input_bytes": wire_size([messages, TOOL_SCHEMAS]), "input_limit_bytes": self.limit,
            "messages": [{"role": message["role"], "bytes": wire_size(message)} for message in messages],
            "history": list(reversed(history)), "memory": used, "tool_results": list(reversed(results)),
        }
        return messages, snapshot, sources, _ms(started)

    def include(self, messages, message, payload):
        previous = message["content"]
        message["content"] = dump_result(payload)
        if self.fits(messages):
            return True
        message["content"] = previous
        return False


def _fact_ref(fact):
    return {"fact_id": fact.fact_id, "version": fact.version}


def _chunk_ref(hit):
    return {key: hit[key] for key in ("document_id", "version", "chunk_id")}


def _tool_name(name):
    return name if name in _TOOL_NAMES else "unknown_tool"


def _repeat_key(call):
    args = call.arguments
    if isinstance(args, dict):
        args = {key: value for key, value in args.items() if key not in _IGNORED_ARGS}
    return call.name, json.dumps(args, ensure_ascii=False, sort_keys=True)


async def _execute(turn, call):
    started = time.perf_counter()
    outcome = {}
    tool_status = {"name": _tool_name(call.name), "ok": False}
    try:
        if not isinstance(call.arguments, dict) or "_raw" in call.arguments:
            outcome = {"ok": False, "error": "invalid_arguments"}
        else:
            outcome = await execute(call.name, call.arguments, turn)
        error = outcome.get("error")
        tool_status.update(ok=bool(outcome.get("ok")), error=(
            error if isinstance(error, str) and error in _TOOL_ERRORS else "tool_error" if error else None
        ))
        if type(outcome.get("status")) is int:
            tool_status["http_status"] = outcome["status"]
    except asyncio.CancelledError:
        tool_status["error"] = "cancelled"
        raise
    except Exception:
        outcome = {"ok": False, "error": "tool_unavailable"}
        tool_status["error"] = "tool_unavailable"
    finally:
        duration = _ms(started)
        await turn.repo.add_span(turn.state.request_id, "tool", duration, tool_status)
        if call.name == "search_knowledge":
            await turn.repo.add_span(turn.state.request_id, "search", duration, {
                **tool_status,
                "index_version": outcome.get("index_version"),
                "filters": outcome.get("filters", []),
                "min_score": turn.settings.min_score,
                "k": turn.settings.search_k,
                "search_strategy": "hybrid_bm25" if turn.settings.search_hybrid else "dense",
                "access_role": turn.identity.role,
                "hits": [{**_chunk_ref(hit), "score": hit["score"]} for hit in outcome.get("hits", [])],
                "ranked_hits": outcome.get("ranked_hits", []),
                "excluded_count": len(outcome.get("excluded", [])),
            })
    return outcome, tool_status


async def _complete(turn, messages, on_token, step, output_limit, max_attempts, usage):
    attempts = []
    started = time.perf_counter()
    live = isinstance(turn.llm, LiveLLM)
    remaining = output_limit * 4
    clipped = False
    ttft = None
    result = LLMResult(model="injected", status="failed", estimated=False)

    async def local_token(text):
        nonlocal remaining, clipped, ttft
        data = text.encode()
        if len(data) > remaining:
            clipped = True
        prefix = data[:remaining].decode(errors="ignore")
        remaining = max(0, remaining - len(data))
        if ttft is None and prefix:
            ttft = _ms(started)
        await on_token(prefix)

    try:
        if live:
            return await turn.llm.complete(
                messages, TOOL_SCHEMAS, on_token, max_attempts=max_attempts,
                max_output_tokens=output_limit, on_attempt=attempts.append,
            )
        result = await turn.llm.complete(messages, TOOL_SCHEMAS, local_token)
        if clipped or result.output_tokens > output_limit:
            result.status, result.error = "limited", "исчерпан лимит вывода модели"
        return result
    except asyncio.CancelledError:
        result.status, result.error = "cancelled", "cancelled"
        raise
    finally:
        if not live:
            result.latency_ms = result.latency_ms or _ms(started)
            if result.ttft_ms is None:
                result.ttft_ms = ttft
            attempts.append(result)
        for item in attempts:
            usage["attempts"] += 1
            usage["output_tokens_reserved"] += output_limit
            usage["input_tokens"] += item.input_tokens
            usage["output_tokens"] += item.output_tokens
            await _record_llm(turn, item, step, output_limit, live)


async def _record_llm(turn, result, step, output_limit, live):
    price = turn.settings.pricing
    cost = reason = None
    if not live:
        reason = "local_or_mock"
    elif not (result.input_tokens or result.output_tokens):
        reason = "usage_unavailable"
    elif "input_per_million" in price and "output_per_million" in price:
        cost = (
            result.input_tokens * price["input_per_million"]
            + result.output_tokens * price["output_per_million"]
        ) / 1_000_000
    else:
        reason = "pricing_unavailable"
    error = result.error if live else {
        "limited": "output_limit", "cancelled": "cancelled", "failed": "model_error",
    }.get(result.status, "")
    metrics = {
        "model": result.model if live or result.model == "scripted" else "injected",
        "prompt_version": turn.settings.prompt_version,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "ttft_ms": result.ttft_ms,
        "status": result.status,
        "attempt": result.attempt,
        "estimated": result.estimated,
        "cost_usd": cost,
        "error": error,
    }
    request_id = turn.state.request_id
    await turn.repo.add_llm_call({
        **metrics, "request_id": request_id, "latency_ms": result.latency_ms,
    })
    await turn.repo.add_span(request_id, "llm", result.latency_ms, {
        **metrics, "step": step, "retry": result.attempt > 1, "cost_unavailable_reason": reason,
        "provider_status": result.provider_status if live else None,
        "generation": {
            "temperature": turn.llm.temperature if live else None,
            "max_output_tokens": output_limit,
        },
    })


def _done(state, status="completed", answer="", sources=None, proposals=None, error="", replay=False):
    return {
        "request_id": state.request_id,
        "status": state.status if replay else status,
        "config": state.config_name,
        "prompt_version": state.prompt_version,
        "index_version": state.index_version,
        "sources": state.sources if replay else sources or [],
        "proposal_ids": proposals or [],
        "replay": replay,
        "error": error,
        "answer": state.answer if replay else answer,
    }
