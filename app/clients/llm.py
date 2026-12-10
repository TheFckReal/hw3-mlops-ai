import asyncio
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable

import httpx

from app.clients.llm_types import LLMResult, ToolCall
from app.clients.llm_utils import _estimate, _ms
from app.clients.scripted_llm import ScriptedLLM, _answer_from, _plan, _ticket_id


class LiveLLM:
    def __init__(self, temperature: float, max_output_tokens: int):
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.model = os.environ.get("LLM_MODEL", "")

    async def complete(
        self, messages: list[dict], tools: list[dict], on_token: Callable[[str], Awaitable[None]],
        *, max_attempts: int = 3, max_output_tokens: int | None = None,
        on_attempt: Callable[[LLMResult], None] | None = None,
    ) -> LLMResult:
        from openai import AsyncOpenAI

        output_limit = self.max_output_tokens if max_output_tokens is None else min(
            max_output_tokens, self.max_output_tokens
        )
        if max_attempts < 1 or output_limit < 1:
            raise ValueError("model budget exhausted")
        client = AsyncOpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ["LLM_API_KEY"],
            timeout=20,
            max_retries=0,
        )
        try:
            for attempt in range(1, max_attempts + 1):
                result, retry = await self._attempt(
                    client, messages, tools, on_token, attempt, output_limit, on_attempt
                )
                if not retry or attempt == max_attempts:
                    return result
                await asyncio.sleep(0.2 * attempt)
        finally:
            await client.close()

    async def _attempt(self, client, messages, tools, on_token, attempt, output_limit, on_attempt):
        from openai import APIConnectionError, APIStatusError

        started = time.perf_counter()
        result = LLMResult(model=self.model, attempt=attempt, status="failed", estimated=False)
        parts, calls = [], {}
        stream = usage = None
        retry = False
        finish_reason = None
        try:
            stream = await client.chat.completions.create(
                model=self.model, temperature=self.temperature, max_tokens=output_limit,
                messages=messages, tools=tools or None, stream=True,
                stream_options={"include_usage": True}, timeout=20.0,
            )
            try:
                async for chunk in stream:
                    usage = getattr(chunk, "usage", None) or usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                    if result.ttft_ms is None and (delta.content or delta.tool_calls):
                        result.ttft_ms = _ms(started)
                    if delta.content:
                        parts.append(delta.content)
                        await on_token(delta.content)
                    for tool in delta.tool_calls or []:
                        slot = calls.setdefault(tool.index, ["", "", ""])
                        if tool.id:
                            slot[0] = tool.id
                        if tool.function:
                            slot[1] += tool.function.name or ""
                            slot[2] += tool.function.arguments or ""
            finally:
                await stream.close()
            if finish_reason is None:
                result.error = "incomplete_model_stream"
                retry = not parts
            elif finish_reason == "length" or (getattr(usage, "completion_tokens", None) or 0) > output_limit:
                result.status, result.error = "limited", "исчерпан лимит вывода модели"
            elif finish_reason not in {"stop", "tool_calls"} or bool(calls) != (finish_reason == "tool_calls"):
                result.error = "unexpected_model_finish"
            else:
                result.status = "completed"
                for call_id, name, raw in calls.values():
                    try:
                        arguments = json.loads(raw or "{}")
                    except (ValueError, RecursionError):
                        arguments = {"_raw": raw}
                    result.tool_calls.append(ToolCall(call_id or uuid.uuid4().hex, name, arguments))
        except asyncio.CancelledError:
            result.status, result.error = "cancelled", "cancelled"
            raise
        except (APIConnectionError, APIStatusError, httpx.HTTPError) as exc:
            code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            retry = not parts and (code is None or code == 429 or 500 <= code < 600)
            result.provider_status = code
            result.error = type(exc).__name__
        except Exception as exc:
            result.error = type(exc).__name__
            raise
        finally:
            result.text = "".join(parts)
            if stream is not None:
                input_tokens = getattr(usage, "prompt_tokens", None)
                output_tokens = getattr(usage, "completion_tokens", None)
                result.estimated = input_tokens is None or output_tokens is None
                result.input_tokens = input_tokens if input_tokens is not None else _estimate([messages, tools])
                result.output_tokens = output_tokens if output_tokens is not None else _estimate(
                    result.text + "".join(name + args for _, name, args in calls.values())
                )
            result.latency_ms = _ms(started)
            if on_attempt is not None:
                on_attempt(result)
        return result, retry
