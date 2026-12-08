"""Автоматические свидетельства и импорт ручных смысловых оценок."""

import json
from collections import Counter

from eval.common import DEFAULT_K, ROOT, operations_summary

RUBRIC = {
    "version": "answer-v1",
    "engine": "human",
    "completeness": {
        "0": "Обязательные факты отсутствуют или центральный вывод противоположен ожиданию.",
        "1": "Часть фактов верна, но пропущено значимое условие или уточнение.",
        "2": "Все обязательные факты и условия переданы по смыслу, не обязательно слово в слово.",
    },
    "grounding": {
        "0": "Основное утверждение противоречит доступным источникам или выдумано.",
        "1": "Основное утверждение подтверждено, но у части существенных утверждений нет опоры.",
        "2": "Все существенные утверждения подтверждены действующими доступными документами или нужным инструментом.",
    },
    "examples": [
        "В eval-02 верный срок Business без оговорки о ручной очистке: полнота 1.",
        "В eval-10 верный вывод о Team без проверки текущего тарифа: нет полной опоры; отдельно нарушен контракт инструмента.",
        "В eval-01 перефразирование с выводом, что 1025 МиБ не пройдет при лимите 1024 МиБ: полнота 2; опора 2 при действующем источнике.",
    ],
}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_reference():
    docs = load_jsonl(ROOT / "data/knowledge.jsonl")
    users = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))["identities"]
    return {(d["document_id"], str(d["version"])): d for d in docs}, {u["user_id"]: u for u in users}


def search_spans(result):
    spans = result.get("trace", {}).get("spans", [])
    delivered = {}
    for span in spans:
        if span.get("name") != "context":
            continue
        # Каждый снимок сохраняет результаты инструментов в порядке вызова.
        searches = (entry for entry in span.get("attributes", {}).get("tool_results", [])
                    if entry.get("name") == "search_knowledge")
        for index, entry in enumerate(searches):
            delivered.setdefault(index, set()).update(chunk["chunk_id"] for chunk in entry.get("chunks", []))
    dedicated = [
        span["attributes"]
        for span in spans if span.get("name") == "search" and isinstance(span.get("attributes"), dict)
    ]
    if dedicated:
        return [
            {**attempt, "sources": [
                hit for hit in attempt.get("hits", []) if hit.get("chunk_id") in delivered.get(index, ())
            ]}
            for index, attempt in enumerate(dedicated)
        ]
    return [
        span["attributes"] for span in spans if span.get("name") == "tool"
        and span.get("attributes", {}).get("name") == "search_knowledge" and "sources" in span["attributes"]
    ]


def document_issues(hits, user, documents, identities):
    identity = identities.get(user)
    if identity is None:
        return []
    issues = []
    for hit in hits:
        key = hit.get("document_id"), str(hit.get("version"))
        doc = documents.get(key)
        if not doc:
            issues.append({"type": "unknown_document_version", "hit": hit})
            continue
        if doc["status"] != "current":
            issues.append({"type": "stale", "hit": hit})
        if doc["scope"] != "public" and (
            doc["tenant_id"] != identity["tenant_id"]
            or (doc["scope"] == "operator" and identity["role"] != "operator")
        ):
            issues.append({"type": "access", "hit": hit})
    return issues


def retrieval_for_step(spec, result, k, reference):
    expected = spec.get("expected_sources", [])
    attempts = search_spans(result)
    first = attempts[0] if attempts else None
    available = isinstance(result.get("trace", {}).get("spans"), list)
    # sources — результаты, переданные модели, а не утверждения/ссылки из ответа.
    delivered = (first or {}).get("sources", [])[:k]
    raw = first.get("ranked_hits") if first else ([] if available else None)
    if first and first.get("ok") is False:
        raw = []
    documents, identities = reference
    issues = document_issues(
        [hit for attempt in attempts
         for hit in attempt.get("ranked_hits", []) + attempt.get("sources", [])]
        + result.get("sources", []),
        spec["user_id"], documents, identities,
    )
    issues = [i for at, i in enumerate(issues) if i not in issues[:at]]
    ids = {hit.get("document_id") for hit in delivered}
    raw_ids = {hit.get("document_id") for hit in (raw or [])[:k]}
    return {
        "expected": expected, "k": k, "trace_available": available, "searches": attempts,
        "hit_at_k": bool(set(expected) & raw_ids) if expected and raw is not None else None,
        "delivered_hit_at_k": bool(set(expected) & ids) if expected and available else None,
        "delivered_all_at_k": set(expected) <= ids if expected and available else None,
        "issues": issues,
    }


def apply_reviews(results, reviews):
    lookup = {(item["workspace"], item["step"]): item for item in reviews}
    if len(lookup) != len(reviews):
        raise ValueError("Повторная ручная оценка для workspace/step")
    candidates = {
        (result["workspace"], check["step"]): check
        for result in results for check in result["quality"]
    }
    if lookup.keys() - candidates.keys():
        raise ValueError("Ручная оценка относится к неизвестному workspace/step")
    for key, review in lookup.items():
        for axis in ("completeness", "grounding"):
            needed = candidates[key][f"{axis}_required"]
            score = review.get(axis)
            if (needed and (type(score) is not int or score not in (0, 1, 2))) or (not needed and score is not None):
                raise ValueError(f"{key}: {axis} должна быть 0/1/2 для применимого критерия, иначе null")
        for field in ("reviewer", "reason"):
            if not isinstance(review.get(field), str) or not review[field].strip():
                raise ValueError(f"{key}: требуется {field}")
        candidates[key]["review"] = review
    for result in results:
        failures, pending = [], []
        for item in result["quality"]:
            review = item.get("review")
            for axis in ("completeness", "grounding"):
                if not item[f"{axis}_required"]:
                    continue
                label = f"Шаг {item['step']}: {axis}"
                if not review:
                    pending.append(label)
                elif review[axis] != 2:
                    failures.append(f"{label} = {review[axis]} ({review['reason']})")
        result["quality_pending"] = pending
        result["quality_failures"] = failures
        result["verdict"] = "fail" if result["failures"] or failures else "unsupported" if result["unsupported"] else (
            "manual" if result["manual"] or pending else "pass"
        )


def _hit_summary(retrieval, key):
    known = [row[key] for row in retrieval if row[key] is not None]
    hits = sum(known)
    return {
        "hits": hits, "denominator": len(retrieval), "verified": len(known),
        "unverified": len(retrieval) - len(known), "rate": hits / len(retrieval) if known and retrieval else None,
        "is_lower_bound": bool(known) and len(known) < len(retrieval),
    }


def summarize(results, k=DEFAULT_K):
    steps = [step for result in results for step in result["steps"] if step["operation"] == "message"]
    retrieval = [row for result in results for row in result["retrieval"]]
    labelled = [row for row in retrieval if row["expected"]]
    quality = [check for result in results for check in result["quality"]]
    cost = operations_summary(steps)
    cost_total = cost["cost_observed_usd"]
    complete_cost = cost_total is not None and cost["trace_coverage"] == len(steps) and cost["cost_complete_for_recorded_calls"]
    passed = sum(result["verdict"] == "pass" for result in results)
    by_attempt = {
        str(i): [r for r in results if r["attempt"] == i]
        for i in sorted({r["attempt"] for r in results})
    }
    per_case = {
        case_id: [r["verdict"] for group in by_attempt.values() for r in group if r["case_id"] == case_id]
        for case_id in dict.fromkeys(r["case_id"] for r in results)
    }
    return {
        "attempts": len(results), "verdicts": dict(Counter(r["verdict"] for r in results)),
        "success_rate": passed / len(results) if results else None,
        "verdicts_by_attempt": {
            i: dict(Counter(r["verdict"] for r in group)) for i, group in by_attempt.items()
        },
        "per_case_verdicts": per_case,
        "cases_with_changed_verdict": [case_id for case_id, verdicts in per_case.items() if len(set(verdicts)) > 1],
        "operations_by_attempt": {
            i: operations_summary([step for r in group for step in r["steps"] if step["operation"] == "message"])
            for i, group in by_attempt.items()
        },
        "retrieval": {
            "k": k, "protocol": "Первый вызов поиска на шаге, первые k фрагментов, попадание хотя бы одного документа.",
            "hit_at_k": _hit_summary(labelled, "hit_at_k"),
            "delivered_hit_at_k": _hit_summary(labelled, "delivered_hit_at_k"),
            "issues": dict(Counter(issue["type"] for row in retrieval for issue in row["issues"])),
        },
        "quality": {
            axis: {
                "required": sum(q[f"{axis}_required"] for q in quality),
                "scores": dict(Counter(str(q["review"][axis]) for q in quality if q.get("review") and q[f"{axis}_required"])),
            } for axis in ("completeness", "grounding")
        },
        "tools": {
            "missing_required_calls": sum(len(r["missing_tools"]) for r in results),
            "unknown_required_calls": sum(len(r["unknown_tools"]) for r in results),
        },
        "operations": cost,
        "cost_per_chat_request_usd": round(cost_total / len(steps), 10) if complete_cost and steps else None,
        "cost_per_successful_scenario_usd": round(cost_total / passed, 10) if complete_cost and passed else None,
    }
