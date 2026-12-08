"""Нагрузка на запущенный сервис. Смесь запросов фиксирована."""

import argparse
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

if not __package__:  # make load запускает файл напрямую
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import common

ARTIFACTS = common.ARTIFACTS
MIX = (
    "Можно загрузить файл 800 МиБ на Team?",
    "Какой у моей организации сейчас тариф?",
    "Есть ли сейчас проблема с загрузкой у нас?",
    "Сколько дней хранится корзина на Team?",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-start-interval", type=float, default=0,
                        help="Для одиночного клиента: интервал между началами запросов, секунды")
    parser.add_argument("--base-url", default="http://localhost:8453")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--allow-scripted", action="store_true", help="Разрешить диагностику на имитаторе")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.concurrency < 1 or args.count < 1 or args.warmup < 0:
        parser.error("--concurrency и --count должны быть положительными, --warmup — неотрицательным")
    if not 0 <= args.min_start_interval < float("inf") or (args.min_start_interval and args.concurrency != 1):
        parser.error("--min-start-interval должен быть конечным и неотрицательным; pacing требует --concurrency=1")
    config, warmup, rows, elapsed, error = None, [], [], 0.0, None
    workspace = f"load-{uuid.uuid4().hex}"
    try:
        limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
        with httpx.Client(timeout=common.TIMEOUT, limits=limits) as client:
            response = client.get(f"{args.base_url}/api/config", headers=common.auth(args.user), timeout=10)
            response.raise_for_status()
            config = response.json()
            if config.get("name") != args.config:
                raise ValueError(f"сервер запущен как {config.get('name')}, а запрошен {args.config}")
            if config.get("llm_mode") == "scripted" and not args.allow_scripted:
                raise ValueError("сервер использует имитатор; для диагностики: --allow-scripted")
            next_start = 0.0

            def sample(index, *, warmup=False):
                nonlocal next_start
                if args.min_start_interval:
                    remaining = next_start - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    next_start = time.perf_counter() + args.min_start_interval
                return _one(client, args.base_url, index, workspace, args.user, warmup=warmup)

            warmup = [sample(index, warmup=True) for index in range(args.warmup)]
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                started = time.perf_counter()
                rows = list(pool.map(sample, range(args.count)))
                elapsed = time.perf_counter() - started
            # Запросы диагностических данных не создают нагрузку во время замера.
            for row in [*warmup, *rows]:
                row["trace"], row["trace_error"] = common.fetch_trace(client, args.base_url, args.user, row["request_id"])
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    summary = _summary(rows, elapsed, args.concurrency, config)
    target = common.write_artifact(
        args.artifact_dir, f"load-{args.config}-c{args.concurrency}",
        {
            "metadata": common.metadata(
                config, count=args.count, concurrency=args.concurrency, warmup=args.warmup,
                min_start_interval_s=args.min_start_interval,
                mix=MIX, workspace=workspace, user=args.user, timeout_s=common.TIMEOUT,
                allow_scripted=args.allow_scripted,
            ),
            "summary": summary, "warmup": warmup, "requests": rows, "error": error,
        },
    )
    print(
        f"c={args.concurrency} success={summary['success']}/{summary['count']} "
        f"p50/p95 ttft={summary['ttft_p50']}/{summary['ttft_p95']} "
        f"p50/p95 total={summary['total_p50']}/{summary['total_p95']} "
        f"rps={summary['rps']}"
    )
    print(target)
    if error:
        print(error)
    return int(error is not None)


def _one(client, base: str, index: int, workspace: str, user: str, *, warmup: bool = False) -> dict:
    text = MIX[index % len(MIX)]
    body = {
        "conversation_id": f"{'warmup' if warmup else 'sample'}-{index}",
        "workspace": workspace, "text": text, "idempotency_key": uuid.uuid4().hex,
    }
    return {
        "warmup": warmup, "index": index, "input": body,
        **common.chat(client, base, user, body),
    }


def _summary(rows: list[dict], elapsed: float, concurrency: int, config: dict | None) -> dict:
    finished = [row for row in rows if not row["warmup"]]
    metrics = common.operations_summary(finished)
    return {
        **metrics,
        "config": (config or {}).get("name"),
        "concurrency": concurrency,
        "elapsed_s": round(elapsed, 6),
        "ttft_p50": metrics["client_ttft_success"]["p50_ms"],
        "ttft_p95": metrics["client_ttft_success"]["p95_ms"],
        "total_p50": metrics["client_total_all"]["p50_ms"],
        "total_p95": metrics["client_total_all"]["p95_ms"],
        "rps": round(len(finished) / elapsed, 3) if elapsed else None,
        "success_rps": round(metrics["success"] / elapsed, 3) if elapsed else None,
        "p95_note": "Линейная интерполяция рангов; на 30 точках p95 зависит от нескольких самых медленных запросов.",
    }


if __name__ == "__main__":
    raise SystemExit(main())
