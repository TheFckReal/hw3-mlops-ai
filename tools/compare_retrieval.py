"""Парное сравнение retrieval на исходных eval-вопросах без вызовов LLM."""

import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from types import SimpleNamespace

from app.clients.embeddings import warmup
from app.services.tools import execute
from app.settings import load_settings
from app.storage.postgres_repo import PostgresRepo


async def main():
    cases_path, state_path = (Path(arg) for arg in sys.argv[1:])
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    state = json.loads(state_path.read_text(encoding="utf-8"))
    users = {u["user_id"]: SimpleNamespace(**u) for u in state["identities"]}
    profiles = [load_settings(Path(f"config/{name}.json")) for name in ("baseline", "candidate")]
    for settings in profiles:
        await asyncio.to_thread(warmup, settings=settings)
    rows = []
    for settings in profiles:
        repo = PostgresRepo(os.environ["DATABASE_URL"], settings.embedding_dim, settings=settings)
        for case in cases:
            for step_no, step in enumerate(case["steps"], 1):
                if step["operation"] != "message" or not step.get("expected_sources"):
                    continue
                ctx = SimpleNamespace(settings=settings, repo=repo, identity=users[step["user_id"]])
                started = perf_counter()
                result = await execute("search_knowledge", {"query": step["text"]}, ctx)
                elapsed_ms = round((perf_counter() - started) * 1000, 3)
                expected = step["expected_sources"]
                top_k = result["ranked_hits"]
                documents = {hit["document_id"] for hit in top_k}
                rows.append({
                    "profile": settings.name, "case": case["case_id"], "step": step_no,
                    "search_strategy": "hybrid_bm25" if settings.search_hybrid else "dense",
                    "expected": expected, "index_version": result["index_version"],
                    "query": result["query"], "top_k": top_k, "elapsed_ms": elapsed_ms,
                    "hit": bool(documents.intersection(expected)), "all_found": documents.issuperset(expected),
                })
    versions = {row["index_version"] for row in rows}
    if len(versions) != 1 or None in versions or "" in versions:
        raise RuntimeError(f"ожидался один заполненный индекс; наблюдалось: {versions}")
    summary = {}
    for settings in profiles:
        group = [row for row in rows if row["profile"] == settings.name]
        summary[settings.name] = {
            "steps": len(group),
            "hits": sum(row["hit"] for row in group),
            "all_found": sum(row["all_found"] for row in group),
            "p95_ms": round(quantiles([row["elapsed_ms"] for row in group], n=20, method="inclusive")[-1], 3),
        }
    print(json.dumps({"protocol": "paired-user-text-top-k", "summary": summary, "results": rows},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
