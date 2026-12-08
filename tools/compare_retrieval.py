"""Парное сравнение retrieval на исходных eval-вопросах без вызовов LLM."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from app.services.tools import execute
from app.settings import load_settings
from app.storage.postgres_repo import PostgresRepo


async def main():
    cases_path, state_path = (Path(arg) for arg in sys.argv[1:])
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    state = json.loads(state_path.read_text(encoding="utf-8"))
    users = {u["user_id"]: SimpleNamespace(**u) for u in state["identities"]}
    profiles = [load_settings(Path(f"config/{name}.json")) for name in ("baseline", "candidate")]
    rows = []
    for settings in profiles:
        repo = PostgresRepo(os.environ["DATABASE_URL"], settings.embedding_dim, settings=settings)
        for case in cases:
            for step_no, step in enumerate(case["steps"], 1):
                if step["operation"] != "message" or not step.get("expected_sources"):
                    continue
                ctx = SimpleNamespace(settings=settings, repo=repo, identity=users[step["user_id"]])
                result = await execute("search_knowledge", {"query": step["text"]}, ctx)
                expected = step["expected_sources"]
                rows.append({
                    "profile": settings.name, "case": case["case_id"], "step": step_no,
                    "expected": expected, "index_version": result["index_version"],
                    "query": result["query"], "top_k": result["ranked_hits"],
                    "hit": any(hit["document_id"] in expected for hit in result["ranked_hits"]),
                })
    versions = {row["index_version"] for row in rows}
    if len(versions) != 1 or None in versions or "" in versions:
        raise RuntimeError(f"ожидался один заполненный индекс; наблюдалось: {versions}")
    print(json.dumps({"protocol": "paired-user-text-top-k", "results": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
