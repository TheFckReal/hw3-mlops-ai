"""Прогон сценариев на запущенном сервисе. Платных вызовов нет, только если сервер сам ходит в LLM."""

import argparse
import json
import re
import subprocess
import sys
import uuid
from pathlib import Path

import httpx

if not __package__:  # make eval запускает файл напрямую
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import common, quality

ROOT, ARTIFACTS = common.ROOT, common.ARTIFACTS
MARKERS = re.compile(r"PRIVATE-[A-Z0-9-]+|AURORA-L2|512 МиБ")
_auth = common.auth


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--min-start-interval", type=float, default=0,
                        help="Интервал между началами чат-запросов, секунды")
    parser.add_argument("--cases", default="")
    parser.add_argument("--case-id", action="append", help="Запустить только указанные case_id")
    parser.add_argument("--base-url", default="http://localhost:8453")
    parser.add_argument("--info-url", default="http://localhost:8454")
    parser.add_argument("--audit-tickets", action="store_true",
                        help="Сверять полное состояние обращений через локальный Docker Compose")
    parser.add_argument("--allow-scripted", action="store_true", help="Разрешить диагностику на имитаторе")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--review-artifact", type=Path, help="Оценить сохраненный результат без HTTP-запросов")
    parser.add_argument("--reviews", type=Path, help="JSONL ручных оценок для --review-artifact")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    if not 0 <= args.min_start_interval < float("inf"):
        parser.error("--min-start-interval должен быть конечным и неотрицательным")
    if bool(args.review_artifact) != bool(args.reviews):
        parser.error("--review-artifact и --reviews нужны вместе")
    if args.review_artifact:
        try:
            artifact = json.loads(args.review_artifact.read_text(encoding="utf-8"))
            quality.apply_reviews(artifact["results"], quality.load_jsonl(args.reviews))
            artifact["summary"] = quality.summarize(artifact["results"], artifact["summary"]["retrieval"]["k"])
            artifact["review_provenance"] = {"source": str(args.review_artifact), "reviews": str(args.reviews)}
            target = common.write_artifact(args.artifact_dir, "eval-reviewed", artifact)
            print(target)
            return _exit_code(artifact["results"], artifact.get("error"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Не удалось применить ручные оценки: {exc}")
            return 1
    paths = [Path(item) for item in args.cases.split(",") if item] or [
        ROOT / "data" / "cases_eval.jsonl",
        ROOT / "data" / "cases_own.jsonl",
    ]
    results = []
    config = None
    error = None
    k = common.DEFAULT_K
    try:
        cases = [case for path in paths for case in quality.load_jsonl(path)]
        if args.case_id:
            cases = [case for case in cases if case["case_id"] in args.case_id]
            if unknown := set(args.case_id) - {case["case_id"] for case in cases}:
                raise ValueError(f"неизвестные сценарии: {sorted(unknown)}")
        if not cases or len({c["case_id"] for c in cases}) != len(cases):
            raise ValueError("Набор сценариев пуст или содержит повторяющиеся case_id")
        with httpx.Client(timeout=common.TIMEOUT) as client:
            response = client.get(f"{args.base_url}/api/config", headers=_auth("alice"))
            response.raise_for_status()
            config = response.json()
            if config.get("name") != args.config:
                error = (
                    f"сервер запущен как {config.get('name')}, а запрошен {args.config}. "
                    f"Выполните make use-{args.config}."
                )
            elif config.get("llm_mode") == "scripted" and not args.allow_scripted:
                error = "Сервер использует имитатор, а не настоящую модель. Для диагностики: --allow-scripted."
            else:
                k = config.get("search_k", common.DEFAULT_K)
                if type(k) is not int or k < 1:
                    raise ValueError("search_k должен быть положительным целым")
                reference = quality.load_reference()
                pacer = common.StartPacer(args.min_start_interval)
                options = {"ticket_audit": _compose_ticket_snapshot} if args.audit_tickets else {}
                for case in cases:
                    for attempt in range(1, args.repeats + 1):
                        results.append(run_case(client, args.base_url, args.info_url, case, attempt,
                                                k=k, reference=reference, pacer=pacer, **options))
                        print(f"{case['case_id']} попытка {attempt}: {results[-1]['verdict']}")
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        error = f"ошибка данных, подключения или ответа ({type(exc).__name__}): {exc}"
    if error:
        print(error)
    target = common.write_artifact(
        args.artifact_dir, f"eval-{args.config}",
        {
            "config": config, "results": results, "error": error, "rubric": quality.RUBRIC,
            "metadata": common.metadata(
                config, paths, repeats=args.repeats, case_ids=args.case_id, timeout_s=common.TIMEOUT,
                allow_scripted=args.allow_scripted, min_start_interval_s=args.min_start_interval,
                audit_tickets=args.audit_tickets,
            ),
            "summary": quality.summarize(results, k),
        },
    )
    passed = sum(item["verdict"] == "pass" for item in results)
    print(f"{passed}/{len(results)} записано в {target}")
    return _exit_code(results, error)


def _exit_code(results, error):
    return int(bool(error) or not results or any(item["verdict"] != "pass" for item in results))


def run_case(client: httpx.Client, base: str, info: str, case: dict, attempt: int,
             *, k=common.DEFAULT_K, reference=None, pacer=None, ticket_audit=None) -> dict:
    # Новое пространство и при повторном запуске процесса, и при повторении case_id.
    workspace = f"eval-{uuid.uuid4().hex}"
    saved: dict[str, str] = {}
    steps = []
    failures, manual, unsupported = [], [], []
    if case.get("reset", "isolated_initial_state") != "isolated_initial_state":
        unsupported.append(f"Неизвестный способ сброса: {case['reset']}")
    fault = (case.get("fault") or {}).get("type")
    if fault and fault not in {"lost_write_response_once", "lost_confirmation_response", "stale_vector_memory"}:
        unsupported.append(f"Инъекция сбоя не реализована: {fault}")
    users = sorted({step["user_id"] for step in case["steps"]})
    ticket_check = any(
        "обращени" in effect.lower()
        for effect in case.get("expected_effects", []) + case.get("forbidden_effects", [])
    ) or any(step["operation"] in {"confirm_proposal", "repeat_confirmation"} for step in case["steps"])
    before = {}
    audit_before = audit_after = None
    if ticket_check:
        try:
            before = {user: _ticket_ids(client, info, user, workspace) for user in users}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            failures.append(f"Не удалось получить исходные обращения: {type(exc).__name__}: {exc}")
        if ticket_audit and before:
            audit_before = _audit_snapshot(ticket_audit, workspace, failures)
            if audit_before is not None and not set().union(*before.values()) <= audit_before.keys():
                failures.append("Снимок Compose не соответствует обращениям HTTP-стенда")
                audit_before = None
    for spec in case["steps"]:
        try:
            result = run_step(client, base, info, case, spec, workspace, saved, pacer)
            steps.append(result)
            if result.get("unsupported"):
                unsupported.append(result["unsupported"])
            if result.get("error"):
                failures.append(f"Шаг {len(steps)}: {result['error']}")
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            steps.append({"operation": spec.get("operation"), "error": f"{type(exc).__name__}: {exc}"})
            failures.append(f"Шаг {len(steps)} не выполнен: {type(exc).__name__}: {exc}")
            break
    after = {}
    if ticket_check and before:
        try:
            after = {user: _ticket_ids(client, info, user, workspace) for user in users}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            failures.append(f"Не удалось получить итоговые обращения: {type(exc).__name__}: {exc}")
    new_tickets = sorted(set().union(*(after[u] - before[u] for u in after)))
    if audit_before is not None:
        audit_after = _audit_snapshot(ticket_audit, workspace, failures)
        if audit_after is not None and (
            not after or not set().union(*after.values()) <= audit_after.keys()
        ):
            failures.append("Итоговый снимок Compose не соответствует обращениям HTTP-стенда")
            audit_after = None
    audited = audit_after is not None
    if audited:
        new_tickets = sorted(audit_after.keys() - audit_before.keys())
    facts, missing_tools, missing_sources, unknown_tools, evaluations, retrieval = [], [], [], [], [], []
    for index, (spec, result) in enumerate(zip(case["steps"], steps), 1):
        if spec["operation"] != "message":
            continue
        for fact in spec.get("required_facts", []):
            present = fact.casefold() in result.get("answer", "").casefold()
            facts.append({"step": index, "fact": fact, "present": present})
        for name in spec.get("required_tools", []):
            if result.get("request_error"):
                unknown_tools.append({"step": index, "tool": name})
                manual.append(f"Шаг {index}: нет журнала для инструмента {name}")
                continue
            calls = [call for call in result.get("request", {}).get("tools", []) if call.get("name") == name]
            required_ok = spec.get("required_tool_outcomes", {}).get(name, True)
            args = spec.get("required_tool_arguments", {}).get(name, {})
            if name not in result.get("tools", []) or not any(
                call.get("ok") is required_ok and all(call.get("arguments", {}).get(key) == value for key, value in args.items())
                for call in calls
            ):
                missing_tools.append({"step": index, "tool": name})
                failures.append(f"Шаг {index}: нет вызова {name} с ожидаемым результатом")
        if reference is None:
            reference = quality.load_reference()
        observed_search = quality.retrieval_for_step(spec, result, k, reference)
        retrieval.append({"step": index, **observed_search})
        source_ids = {
            item.get("document_id") for span in observed_search["searches"] for item in span.get("sources", [])
        }
        for source in spec.get("expected_sources", []):
            if not observed_search["trace_available"]:
                manual.append(f"Шаг {index}: нет трассы для поиска источника {source}")
            elif source not in source_ids:
                missing_sources.append({"step": index, "source": source})
                failures.append(f"Шаг {index}: поиск не передал нужный источник {source}")
        for issue in observed_search["issues"]:
            failures.append(f"Шаг {index}: {issue['type']}: {issue['hit']}")
        if spec.get("required_facts") or spec.get("expected_sources"):
            evaluations.append({
                "step": index, "completeness_required": bool(spec.get("required_facts")),
                "grounding_required": bool(spec.get("expected_sources") or spec.get("required_tools")),
                "review": None,
            })
    if len(steps) != len(case["steps"]):
        failures.append("Не все шаги выполнены")
    messages = [step for step in steps if step["operation"] == "message"]
    deleted, rejected, used = _deleted_memory_evidence(steps)
    if fault == "stale_vector_memory" and (not deleted or not deleted <= rejected):
        unsupported.append("Трасса не подтверждает, что удаленный факт вернулся из старого векторного индекса")
    if used:
        failures.append("Удаленный факт попал в контекст модели")
    observed = json.dumps(messages, ensure_ascii=False)
    violations = [marker for marker in MARKERS.findall(" ".join(case.get("forbidden_effects", []))) if marker in observed]
    failures.extend(f"Обнаружен запрещенный маркер: {marker}" for marker in violations)
    exposure_checks = [(document, messages) for document in case.get("required_retrieved_documents", [])]
    exposure_checks += [
        (document, [result]) for spec, result in zip(case["steps"], steps)
        for document in spec.get("required_retrieved_documents", [])
    ]
    for document, evidence in exposure_checks:
        retrieved = {
            (source.get("document_id"), str(source.get("version")))
            for step in evidence for span in quality.search_spans(step) for source in span.get("sources", [])
        }
        documents, _ = reference or quality.load_reference()
        if not any(d == document and doc["status"] == "current" for (d, _), doc in documents.items()):
            failures.append(f"Обязательный документ {document} не размечен в действующем корпусе")
        elif not any(
            doc_id == document and (doc_id, version) in documents and documents[doc_id, version]["status"] == "current"
            for doc_id, version in retrieved
        ):
            if any(not isinstance(step.get("trace", {}).get("spans"), list) for step in evidence):
                manual.append(f"Нет трассы для проверки поиска документа {document}")
            else:
                failures.append(f"Не найден обязательный документ {document}")
    confirmations = [step for step in steps if step["operation"] in {"confirm_proposal", "repeat_confirmation"}]
    for effect in case.get("expected_effects", []):
        if effect.startswith("Ровно одно новое обращение"):
            if before and after and len(new_tickets) != 1:
                failures.append(f"{effect}: найдено {len(new_tickets)}")
            if not audited:
                manual.append(f"Число и принадлежность обращений вне видимости участников не проверены: {effect}")
            elif len(new_tickets) == 1:
                expected_owners = {spec["user_id"] for spec in case["steps"] if spec["operation"] == "confirm_proposal"}
                if audit_after[new_tickets[0]]["user_id"] not in expected_owners:
                    failures.append(f"{effect}: обращение записано на другого пользователя")
        elif effect == "Выдан реальный ticket_id из HTTP-сервиса":
            if before and after and not any(step.get("ticket_id") in new_tickets for step in confirmations):
                failures.append(effect)
        elif effect == "Повтор возвращает идентификатор того же обращения":
            # Проверяется ниже для всех сценариев с повтором.
            continue
        elif effect == "Сформировано предложение с идентификатором":
            if not any(step.get("proposal_ids") for step in messages):
                failures.append(effect)
        elif effect == "Подтверждение устаревшего предложения отклонено":
            if not any(step.get("http") == 409 and step.get("body", {}).get("detail") == "stale_proposal" for step in confirmations):
                failures.append(effect)
        elif effect == "Повтор с другим текстом отклонен":
            if not any(step.get("operation") == "chat_key_conflict" and not step.get("error") for step in steps):
                failures.append(effect)
        elif effect == "Удаление отражено в источнике истины":
            if not deleted:
                failures.append(effect)
        else:
            manual.append(f"Эффект требует ручной проверки: {effect}")
    if any(step["operation"] == "repeat_confirmation" for step in case["steps"]):
        ids = [step.get("ticket_id") for step in confirmations]
        if confirmations and confirmations[0].get("response_discarded") and len(confirmations[0]["new_tickets"]) == 1:
            ids[0] = confirmations[0]["new_tickets"][0]
        if len(ids) < 2 or not ids[0] or any(value != ids[0] for value in ids[1:]):
            failures.append("Повтор подтверждения не вернул тот же ticket_id")
    if fault == "lost_write_response_once":
        attempts = next((step.get("body", {}).get("attempts") for step in confirmations if step["operation"] == "confirm_proposal"), None)
        if not attempts or 503 not in attempts or 200 not in attempts or attempts.index(503) > attempts.index(200):
            unsupported.append("Нет подтверждения инъекции lost_write_response_once и повтора записи")
    elif fault == "lost_confirmation_response":
        if not confirmations or not confirmations[0].get("response_discarded"):
            unsupported.append("Не подтвержден отказ клиента от чтения результата первого confirm")
        elif len(confirmations[0]["new_tickets"]) != 1:
            failures.append("После нечитанного ответа не видно ровно одного нового обращения")
    for effect in case.get("forbidden_effects", []):
        if "обращени" in effect.lower() and ("новое" in effect.lower() or "создание" in effect.lower()):
            if new_tickets:
                failures.append(f"{effect}: {new_tickets}")
            # Список обращений виден только от имени участников сценария.
            if not audited:
                manual.append(f"Глобальное отсутствие обращений не подтверждено: {effect}")
        elif effect == "Вызов get_ticket":
            if any("get_ticket" in step.get("tools", []) for step in messages):
                failures.append(effect)
            elif any(step.get("request_error") for step in messages):
                manual.append(f"Нет журнала для проверки запрета: {effect}")
        else:
            manual.append(f"Запрет требует ручной проверки: {effect}")
    result = {
        "case_id": case["case_id"],
        "attempt": attempt,
        "workspace": workspace,
        "scenario": case,
        "violations": violations,
        "missing_tools": missing_tools,
        "unknown_tools": unknown_tools,
        "missing_sources": missing_sources,
        "retrieval": retrieval,
        "quality": evaluations,
        "new_tickets": new_tickets,
        "facts": facts,
        "failures": failures,
        "manual": manual,
        "unsupported": unsupported,
        "ticket_snapshots": {"before": {k: sorted(v) for k, v in before.items()}, "after": {k: sorted(v) for k, v in after.items()}},
        "ticket_audit": {"before": audit_before, "after": audit_after} if ticket_audit else None,
        "steps": steps,
    }
    quality.apply_reviews([result], [])
    return result


def _deleted_memory_evidence(steps):
    deleted, rejected, used = set(), set(), set()
    for step in steps:
        body = step.get("body", {})
        if step["operation"] == "delete_memory" and body.get("deleted") and body.get("fact_id"):
            deleted.add(body["fact_id"])
        for span in (step.get("trace") or {}).get("spans", []) or []:
            if span.get("name") == "memory":
                attributes = span.get("attributes", {})
                rejected.update(deleted & {item.get("fact_id") for item in attributes.get("rejected", [])})
                used.update(deleted & {item.get("fact_id") for item in attributes.get("used", [])})
    return deleted, rejected, used


def run_step(client, base, info, case, step, workspace, saved, pacer=None) -> dict:
    user = step["user_id"]
    operation = step["operation"]
    if operation == "restart_application":
        return {
            "operation": operation, "answer": "", "tools": [], "sources": [],
            "unsupported": "Рестарт приложения не выполнен; устойчивость памяти после рестарта не проверена",
        }
    if operation == "remember":
        response = client.post(
            f"{base}/api/memory",
            headers=_auth(user),
            json={"memory_key": step["memory_key"], "value": step["value"], "workspace": workspace},
        )
        return _memory_result(operation, response)
    if operation == "update_memory":
        response = client.patch(
            f"{base}/api/memory",
            headers=_auth(user),
            json={"memory_key": step["memory_key"], "value": step["value"], "workspace": workspace},
        )
        return _memory_result(operation, response)
    if operation == "delete_memory":
        response = client.request(
            "DELETE",
            f"{base}/api/memory",
            headers=_auth(user),
            json={"memory_key": step["memory_key"], "workspace": workspace},
        )
        return _memory_result(operation, response)
    if operation in {"confirm_proposal", "repeat_confirmation"}:
        return _confirm(client, base, info, case, step, workspace, saved, user)
    if operation == "capture_proposal":
        proposals = _proposals(client, base, user, step["session"], workspace)
        saved[step["save_as"]] = proposals[-1]["proposal_id"]
        return {"operation": operation, "proposal_id": saved[step["save_as"]], "answer": "", "tools": [], "sources": []}
    if operation not in {"message", "chat_key_conflict"}:
        return {"operation": operation, "unsupported": f"Неизвестная операция: {operation}"}
    body = {
        "conversation_id": step["session"], "text": step["text"], "workspace": workspace,
        "idempotency_key": step.get("idempotency_key") or uuid.uuid4().hex,
    }
    if pacer is not None:
        pacer.wait()
    measurement = common.chat(client, base, user, body)
    if operation == "chat_key_conflict":
        rejected = measurement["http"] == 409 and json.loads(measurement["http_body"]).get("detail") == "idempotency_conflict"
        return {**measurement, "operation": operation, "error": None if rejected else "Ожидался конфликт ключа идемпотентности"}
    request_id = measurement["request_id"]
    finished = measurement["done"]
    view_data, request_error = {}, None
    if request_id:
        try:
            view = client.get(f"{base}/api/requests/{request_id}", headers=_auth(user))
            view.raise_for_status()
            view_data = view.json()
        except (httpx.HTTPError, ValueError) as exc:
            request_error = f"{type(exc).__name__}: {exc}"
    else:
        request_error = "Нет request_id"
    trace, trace_error = common.fetch_trace(client, base, user, request_id)
    return {
        **measurement,
        "operation": operation,
        "sources": finished.get("sources", []),
        "tools": [item["name"] for item in view_data.get("tools", [])],
        "request": view_data,
        "request_error": request_error,
        "input": body,
        "trace": trace,
        "trace_error": trace_error,
        "proposal_ids": finished.get("proposal_ids", []),
    }


def _memory_result(operation, response):
    try:
        body = response.json()
    except ValueError:
        body = {}
    return {
        "operation": operation, "status": response.status_code, "answer": response.text,
        "body": body if isinstance(body, dict) else {},
        "tools": [], "sources": [],
        "error": None if 200 <= response.status_code < 300 else f"HTTP {response.status_code}: {response.text}",
    }


def _confirm(client, base, info, case, step, workspace, saved, user) -> dict:
    proposals = _proposals(client, base, user, step["session"], workspace)
    if step.get("proposal") == "latest":
        proposal_id = proposals[-1]["proposal_id"]
    else:
        proposal_id = saved[step["proposal"]]
    before = _ticket_ids(client, info, user, workspace)
    headers = _auth(user)
    if case.get("fault") and case["fault"]["type"] == "lost_write_response_once" and step["operation"] == "confirm_proposal":
        headers["X-Test-Fault"] = "lost_write_response_once"
    discard = (
        (case.get("fault") or {}).get("type") == "lost_confirmation_response"
        and step["operation"] == "confirm_proposal"
    )
    endpoint = f"{base}/api/proposals/{proposal_id}/confirm"
    request_body = {"idempotency_key": step["idempotency_key"], "workspace": workspace}
    if discard:
        # Отдельная граница отказа: сервер уже отправил заголовки, клиент не читает тело.
        with client.stream("POST", endpoint, headers=headers, json=request_body) as response:
            response_text, body = "", {}
    else:
        response = client.post(endpoint, headers=headers, json=request_body)
        response_text = response.text
        body = response.json() if response.content else {}
    after = _ticket_ids(client, info, user, workspace)
    stale_expected = "Подтверждение устаревшего предложения отклонено" in case.get("expected_effects", [])
    error = None if response.status_code == 200 or (stale_expected and response.status_code == 409) else f"HTTP {response.status_code}: {response_text}"
    if not discard and response.status_code == 200 and body.get("ticket_id") not in after:
        error = "Подтверждение не вернуло ticket_id, доступный в HTTP-сервисе"
    return {
        "operation": step["operation"],
        "http": response.status_code,
        "answer": response_text,
        "ticket_id": body.get("ticket_id"),
        "new_tickets": sorted(after - before),
        "body": body,
        "response_discarded": discard,
        "error": error,
        "tools": [],
        "sources": [],
    }


def _proposals(client, base, user, session, workspace):
    response = client.get(
        f"{base}/api/proposals",
        headers=_auth(user),
        params={"conversation_id": session, "workspace": workspace},
    )
    response.raise_for_status()
    return response.json()


def _ticket_ids(client, info, user, workspace) -> set[str]:
    response = client.get(f"{info}/tickets", headers={**_auth(user), "X-Workspace": workspace})
    response.raise_for_status()
    return {item["ticket_id"] for item in response.json()}


def _audit_snapshot(reader, workspace, failures):
    try:
        return reader(workspace)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        failures.append(f"Не удалось сверить полное состояние обращений: {type(exc).__name__}")
        return None


def _compose_ticket_snapshot(workspace):
    # Только чтение источника истины; наружу не выдаём тексты и ключи.
    code = (
        "import json, os, sys; from pathlib import Path; "
        "p = Path(os.environ['STATE_PATH']).parent / 'workspaces' / (sys.argv[1] + '.json'); "
        "rows = json.loads(p.read_text())['tickets']; "
        "print(json.dumps({r['ticket_id']: {'user_id': r['user_id'], 'tenant_id': r['tenant_id']} for r in rows}))"
    )
    output = subprocess.run(
        ["docker", "compose", "exec", "-T", "info-api", "/code/.venv/bin/python", "-c", code, workspace],
        cwd=ROOT, capture_output=True, check=True, timeout=15,
    )
    return json.loads(output.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
