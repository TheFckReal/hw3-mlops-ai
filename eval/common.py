"""HTTP-клиент и общие измерения eval/load; не импортируют приложение."""

import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "reports" / "artifacts"
DEFAULT_K = 4
TIMEOUT = 60


class StartPacer:
    """Минимальный интервал между стартами последовательных запросов."""

    def __init__(self, interval_s: float):
        self.interval_s = interval_s
        self.next_start = None

    def wait(self):
        if not self.interval_s:
            return
        now = time.perf_counter()
        if self.next_start is not None and now < self.next_start:
            time.sleep(self.next_start - now)
            now = time.perf_counter()
        self.next_start = now + self.interval_s


def auth(user: str) -> dict:
    fallback = {
        "alice": "dev-student",
        "boris": "dev-reviewer",
        "anton": "dev-anton",
        "olga": "dev-olga",
    }.get(user, "")
    token = os.environ.get(f"EVAL_TOKEN_{user.upper()}", fallback)
    if not token:
        raise ValueError(f"не задан EVAL_TOKEN_{user.upper()}")
    return {"Authorization": f"Bearer {token}"}


def _sse(lines):
    event, data = "message", []
    for line in lines:
        if not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        else:
            field, sep, value = line.partition(":")
            if sep:
                value = value.removeprefix(" ")
                if field == "event":
                    event = value
                elif field == "data":
                    data.append(value)
    # По SSE сообщение без пустой строки в конце не доставлено.
    if data:
        raise ValueError("поток оборвался внутри события")


def chat(client, base: str, user: str, body: dict) -> dict:
    start = time.perf_counter()
    http, ttft, error, done, request_id, http_body = None, None, None, None, None, None
    tokens, events = [], []
    try:
        with client.stream("POST", f"{base}/api/chat", headers=auth(user), json=body) as response:
            http = response.status_code
            if http != 200:
                response.read()
                http_body = response.text
                error = f"HTTP {http}"
            else:
                for event, payload in _sse(response.iter_lines()):
                    if not isinstance(payload, dict):
                        raise ValueError("ожидался объект JSON")
                    events.append((event, payload))
                    request_id = payload.get("request_id") or request_id
                    if event == "token":
                        text = payload.get("text", "")
                        if not isinstance(text, str):
                            raise ValueError("token.text должен быть строкой")
                        if ttft is None and text.strip():
                            ttft = _ms(start)
                        tokens.append(text)
                    if event == "error":
                        error = f"Ошибка SSE: {payload}"
                    if event == "done":
                        if done is not None:
                            error = "Повторное событие done"
                        done = payload
    except (httpx.HTTPError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    total = _ms(start)
    status = (done or {}).get("status")
    if not error and (status != "completed" or not (done or {}).get("request_id")):
        error = f"Чат не завершился успешно: status={status}, request_id={request_id}"
    if not error and done.get("error"):
        error = f"Чат сообщил об ошибке в done: {done['error']}"
    if not error and ttft is None:
        error = "Чат вернул пустой ответ"
    return {
        "http": http, "http_body": http_body, "ttft_ms": ttft, "duration_ms": total,
        "success": error is None, "status": status, "error": error, "events": events,
        "answer": "".join(tokens), "done": done or {}, "request_id": request_id,
    }


def fetch_trace(client, base, user, request_id):
    if not request_id:
        return {}, "Нет request_id"
    try:
        response = client.get(f"{base}/api/traces/{request_id}", headers=auth(user))
        response.raise_for_status()
        return response.json(), None
    except (httpx.HTTPError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 3)


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    rank = (len(values) - 1) * p / 100
    lo = int(rank)
    frac = rank - lo
    return round(values[lo] * (1 - frac) + values[min(lo + 1, len(values) - 1)] * frac, 3)


def _distribution(values):
    samples = [v for v in values if v is not None]
    return {"count": len(samples), "p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95)}


def operations_summary(rows):
    ok = [r for r in rows if r.get("success") is True]
    trace_rows = [r for r in rows if isinstance(r.get("trace", {}).get("llm_calls"), list)]
    calls = [call for r in trace_rows for call in r["trace"]["llm_calls"]]
    costs = [call["cost_usd"] for call in calls if call.get("cost_usd") is not None]
    counts = Counter(str(r.get("status") or "no_terminal_status") for r in rows)
    llm_spans = [
        span["attributes"] for r in rows for span in r.get("trace", {}).get("spans", [])
        if span.get("name") == "llm" and isinstance(span.get("attributes"), dict)
    ]
    return {
        "count": len(rows), "success": len(ok), "errors": len(rows) - len(ok),
        "success_rate": len(ok) / len(rows) if rows else None,
        "statuses": dict(counts),
        "http_statuses": dict(Counter(str(r.get("http")) for r in rows)),
        "provider_statuses_observed": dict(Counter(
            str(span["provider_status"]) for span in llm_spans if span.get("provider_status") is not None
        )),
        "client_total_all": _distribution(r.get("duration_ms") for r in rows),
        "client_total_success": _distribution(r.get("duration_ms") for r in ok),
        "client_ttft_all_observed": _distribution(r.get("ttft_ms") for r in rows),
        "client_ttft_success": _distribution(r.get("ttft_ms") for r in ok),
        "provider_ttft_observed": _distribution(c.get("ttft_ms") for c in calls),
        "trace_coverage": len(trace_rows),
        "llm_calls_recorded": len(calls),
        "models_observed": sorted({c["model"] for c in calls if c.get("model")}),
        "index_versions_observed": sorted({
            version for r in rows if (version := (
                r.get("done", {}).get("index_version") or r.get("trace", {}).get("request", {}).get("index_version")
            ))
        }),
        "llm_retried_calls": sum((c.get("attempt") or 0) > 1 for c in calls),
        "llm_rate_limit_errors_observed": sum(
            c.get("provider_status") == 429 or c.get("error") == "RateLimitError" for c in (llm_spans or calls)
        ),
        "input_tokens_recorded": sum(c.get("input_tokens") or 0 for c in calls),
        "output_tokens_recorded": sum(c.get("output_tokens") or 0 for c in calls),
        "estimated_usage_calls": sum(bool(c.get("estimated")) for c in calls),
        "cost_observed_usd": round(sum(costs), 10) if costs else None,
        "calls_with_cost": len(costs),
        "cost_complete_for_recorded_calls": len(calls) == len(costs),
    }


def metadata(config, files=(), **parameters):
    config = config or {}
    version = config.get("prompt_version")
    name = config.get("name")
    local_config = ROOT / "config" / f"{name}.json"
    paths = [
        *files, ROOT / "data/knowledge.jsonl", ROOT / "data/service_state.json",
        ROOT / "uv.lock", ROOT / "app/services/tools.py", ROOT / "schema.sql",
        *sorted((ROOT / "eval").glob("*.py")),
    ]
    if name:
        paths.append(local_config)
    if version:
        paths.append(ROOT / "config/prompts" / f"{version}.txt")

    def relative(path):
        return str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, timeout=3, stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    def digest(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None

    working_tree = git("status", "--porcelain")
    try:
        manifest = json.loads(local_config.read_text(encoding="utf-8")) if name else None
    except (OSError, ValueError):
        manifest = None
    return {
        "schema_version": 2, "server_config": config,
        "local_config_unverified_on_server": manifest,
        "randomness": {"seed": None, "note": "Серверный seed не наблюдается; temperature — в локальной конфигурации."},
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(working_tree) if working_tree is not None else None,
        "python": platform.python_version(), "httpx": httpx.__version__,
        "local_files_sha256": {relative(path): digest(path) for path in paths},
        "timing": "TTFT: первый SSE token с непробельным текстом; total: до EOF/ошибки, без чтения трасс.",
        "parameters": parameters,
    }


def write_artifact(directory, prefix, artifact):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = directory / f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}.json"
    with target.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2, allow_nan=False)
    return target
