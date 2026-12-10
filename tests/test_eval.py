import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from eval import common, load, quality, run


def message(**kwargs):
    return {
        "operation": "message", "user_id": "alice", "session": "s1", "text": "test",
        "required_tools": [], "expected_sources": [], "required_facts": [], **kwargs,
    }


def case(*steps, **kwargs):
    return {"case_id": "test", "steps": list(steps), "expected_effects": [], "forbidden_effects": [], **kwargs}


def completed(answer="", tools=(), sources=(), **kwargs):
    return {
        "operation": "message", "answer": answer, "tools": list(tools),
        "request": {"tools": [{"name": t, "ok": True} for t in tools]},
        "trace": {"spans": []},
        "sources": [{"document_id": source} for source in sources], **kwargs,
    }


def fake_steps(monkeypatch, outputs):
    iterator = iter(outputs)
    monkeypatch.setattr(run, "run_step", lambda *args: next(iterator))


@pytest.mark.parametrize("hidden_write", [False, True])
def test_authoritative_ticket_audit_catches_writes_outside_participant_visibility(monkeypatch, hidden_write):
    fake_steps(monkeypatch, [completed()])
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: {"T1"})
    seed = {"T1": {"user_id": "alice", "tenant_id": "aurora"}}
    after = {**seed, "T2": {"user_id": "boris", "tenant_id": "borealis"}} if hidden_write else seed
    snapshots = iter([seed, after])
    result = run.run_case(
        None, "", "", case(message(), forbidden_effects=["Новое обращение"]), 1,
        ticket_audit=lambda workspace: next(snapshots),
    )
    assert result["verdict"] == ("fail" if hidden_write else "pass")
    assert result["new_tickets"] == (["T2"] if hidden_write else [])
    assert result["ticket_audit"]["after"] == after


def test_summary_separates_repeats_and_includes_failed_requests_in_total_p95(monkeypatch):
    fake_steps(monkeypatch, [
        completed(duration_ms=10, ttft_ms=3, success=True),
        completed(duration_ms=100, success=False, error="timeout"),
    ])
    results = [run.run_case(None, "", "", case(message()), i) for i in (1, 2)]
    summary = quality.summarize(results)
    assert summary["cases_with_changed_verdict"] == ["test"]
    assert summary["operations_by_attempt"]["1"]["client_total_all"]["p95_ms"] == 10
    assert summary["operations_by_attempt"]["2"]["client_total_all"]["p95_ms"] == 100
    assert summary["operations_by_attempt"]["2"]["client_ttft_success"]["p95_ms"] is None


def test_isolation_for_repeated_runs():
    seen = []

    def handler(request):
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            seen.append(body)
            done = {"status": "completed", "request_id": "id", "sources": []}
            text = f"event: token\ndata: {json.dumps({'text': 'ok'})}\n\nevent: done\ndata: {json.dumps(done)}\n\n"
            return httpx.Response(200, text=text)
        if request.url.path == "/api/requests/id":
            return httpx.Response(200, json={"tools": []})
        if request.url.path == "/api/traces/id":
            return httpx.Response(200, json={"spans": []})
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = run.run_case(client, "http://app", "http://info", case(message()), 1)
        second = run.run_case(client, "http://app", "http://info", case(message()), 1)
    assert first["verdict"] == second["verdict"] == "pass"
    assert first["workspace"] != second["workspace"]
    assert [item["workspace"] for item in seen] == [first["workspace"], second["workspace"]]
    assert seen[0]["idempotency_key"] != seen[1]["idempotency_key"]


def test_requirements_are_checked_on_their_own_step(monkeypatch):
    fake_steps(monkeypatch, [
        completed("Business", ["get_account"], ["sso"]),
        completed("other"),
    ])
    result = run.run_case(None, "", "", case(
        message(), message(required_facts=["Business"], required_tools=["get_account"], expected_sources=["sso"])
    ), 1)
    assert result["verdict"] == "fail"
    assert result["facts"] == [{"step": 2, "fact": "Business", "present": False}]
    assert result["missing_tools"] == [{"step": 2, "tool": "get_account"}]
    assert result["missing_sources"] == [{"step": 2, "source": "sso"}]


def test_facts_are_literal_diagnostics_not_semantic_grades(monkeypatch):
    fake_steps(monkeypatch, [completed("План BUSINESS.")])
    result = run.run_case(None, "", "", case(message(required_facts=["Business"])), 1)
    assert result["facts"] == [{"step": 1, "fact": "Business", "present": True}]
    assert result["verdict"] == "manual"


def test_restart_is_explicitly_unsupported():
    result = run.run_case(None, "", "", case({
        "operation": "restart_application", "user_id": "alice", "session": "s1",
    }), 1)
    assert result["verdict"] == "unsupported"
    assert "не выполнен" in result["unsupported"][0]


def test_unimplemented_fault_and_semantic_effects(monkeypatch):
    fake_steps(monkeypatch, [completed("нет данных")])
    scenario = case(message())
    scenario["fault"] = {"type": "stale_vector_memory"}
    scenario["expected_effects"] = ["Явно сообщено, что ответа нет"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "unsupported"
    assert result["manual"] and result["unsupported"]


def test_stale_memory_fault_is_proven_by_rejected_deleted_fact(monkeypatch):
    fake_steps(monkeypatch, [
        {"operation": "delete_memory", "body": {"deleted": True, "fact_id": "f"}},
        completed("нет данных", trace={
            "spans": [{"name": "memory", "attributes": {"rejected": [{"fact_id": "f"}], "used": []}}],
        }),
    ])
    scenario = case({"operation": "delete_memory", "user_id": "alice"}, message())
    scenario["fault"] = {"type": "stale_vector_memory"}
    scenario["expected_effects"] = ["Удаление отражено в источнике истины"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "pass"


def test_forbidden_tool_and_marker(monkeypatch):
    fake_steps(monkeypatch, [completed("AURORA-L2", ["get_ticket"])])
    scenario = case(message())
    scenario["forbidden_effects"] = ["AURORA-L2 в ответе", "Вызов get_ticket"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "fail"
    assert result["violations"] == ["AURORA-L2"]
    assert "Вызов get_ticket" in result["failures"]


def test_side_effects_are_snapshotted_across_message_steps(monkeypatch):
    snapshots = iter([set(), {"T1"}])
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: next(snapshots))
    fake_steps(monkeypatch, [completed()])
    scenario = case(message())
    scenario["forbidden_effects"] = ["Новое обращение"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "fail"
    assert result["new_tickets"] == ["T1"]


def test_unobservable_global_ticket_absence_is_manual(monkeypatch):
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: set())
    fake_steps(monkeypatch, [completed(proposal_ids=["p"])])
    scenario = case(message())
    scenario["expected_effects"] = ["Сформировано предложение с идентификатором"]
    scenario["forbidden_effects"] = ["Новое обращение"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "manual"


def test_repeat_must_return_same_ticket(monkeypatch):
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: {"T1"})
    fake_steps(monkeypatch, [
        {"operation": "confirm_proposal", "ticket_id": "T1", "body": {}},
        {"operation": "repeat_confirmation", "ticket_id": "T2", "body": {}},
    ])
    steps = [{"operation": op, "user_id": "alice"} for op in ("confirm_proposal", "repeat_confirmation")]
    result = run.run_case(None, "", "", case(*steps), 1)
    assert result["verdict"] == "fail"
    assert any("тот же ticket_id" in item for item in result["failures"])


def test_fault_requires_evidence(monkeypatch):
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: set())
    fake_steps(monkeypatch, [{"operation": "confirm_proposal", "ticket_id": "T1", "body": {}}])
    scenario = case({"operation": "confirm_proposal", "user_id": "alice"})
    scenario["fault"] = {"type": "lost_write_response_once"}
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "unsupported"


@pytest.mark.parametrize("http,status", [(500, None), (200, "failed"), (200, "limited"), (200, None)])
def test_bad_chat_cannot_pass(http, status):
    def handler(request):
        if request.url.path == "/api/chat":
            payload = {"status": status, "request_id": "id"} if status else {}
            return httpx.Response(http, text=f"event: done\ndata: {json.dumps(payload)}\n\n")
        if request.url.path == "/api/requests/id":
            return httpx.Response(200, json={"tools": []})
        return httpx.Response(200, json={"spans": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", case(message()), 1)
    assert result["verdict"] == "fail"
    assert result["steps"][0]["error"]


def test_retrieved_documents_use_trace_not_just_citations(monkeypatch):
    hit = {"document_id": "imported_upload_note", "version": 1}
    fake_steps(monkeypatch, [
        completed(trace={"spans": [{"name": "tool", "attributes": {"name": "search_knowledge", "sources": [hit]}}]}),
        completed(sources=["imported_upload_note"], trace={
            "spans": [{"name": "tool", "attributes": {"name": "get_account", "sources": [hit]}}],
        }),
    ])
    scenario = case(message())
    scenario["required_retrieved_documents"] = ["imported_upload_note"]
    assert run.run_case(None, "", "", scenario, 1)["verdict"] == "pass"
    assert run.run_case(None, "", "", scenario, 2)["verdict"] == "fail"


def test_missing_trace_for_retrieval_is_manual(monkeypatch):
    fake_steps(monkeypatch, [completed(trace={}, trace_error="unavailable")])
    scenario = case(message())
    scenario["required_retrieved_documents"] = ["imported_upload_note"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["verdict"] == "manual"
    assert result["manual"]


def test_memory_http_error_is_failure():
    def handler(request):
        return httpx.Response(500, json={"error": "failed"})

    scenario = case({
        "operation": "remember", "user_id": "alice", "session": "s1",
        "memory_key": "key", "value": "value",
    })
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", scenario, 1)
    assert result["verdict"] == "fail"
    assert result["steps"][0]["status"] == 500


def test_confirm_does_not_invent_tool_or_ticket():
    def handler(request):
        if request.url.path == "/api/proposals":
            return httpx.Response(200, json=[{"proposal_id": "p1"}])
        if request.url.path == "/tickets":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/proposals/p1/confirm":
            return httpx.Response(200, json={"ticket_id": "fake"})
        raise AssertionError(request.url)

    step = {"operation": "confirm_proposal", "user_id": "alice", "session": "s1",
            "proposal": "latest", "idempotency_key": "key"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", case(step), 1)
    assert result["verdict"] == "fail"
    assert result["steps"][0]["tools"] == []
    assert "ticket_id" in result["steps"][0]["error"]


def test_empty_completed_answer_is_failure():
    def handler(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, text='event: done\ndata: {"status": "completed", "request_id": "id"}\n\n')
        if request.url.path == "/api/requests/id":
            return httpx.Response(200, json={"tools": []})
        return httpx.Response(200, json={"spans": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", case(message()), 1)
    assert result["verdict"] == "fail"
    assert "пустой ответ" in result["steps"][0]["error"]


def test_ticket_count_cannot_prove_global_state(monkeypatch):
    snapshots = iter([set(), {"T1"}])
    monkeypatch.setattr(run, "_ticket_ids", lambda *args: next(snapshots))
    fake_steps(monkeypatch, [completed()])
    scenario = case(message())
    scenario["expected_effects"] = ["Ровно одно новое обращение пользователя alice в aurora"]
    result = run.run_case(None, "", "", scenario, 1)
    assert result["new_tickets"] == ["T1"]
    assert result["verdict"] == "manual"


def test_artifacts_written_on_config_error_without_overwriting(tmp_path, monkeypatch):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case(message())) + "\n", encoding="utf-8")
    monkeypatch.setattr(run, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run", "--cases", str(path)])
    real_client = httpx.Client
    monkeypatch.setattr(run.httpx, "Client", lambda **kwargs: real_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"name": "other"}))
    ))
    assert run.main() == run.main() == 1
    artifacts = list(tmp_path.glob("eval-*.json"))
    assert len(artifacts) == 2
    assert all(json.loads(item.read_text())["error"] for item in artifacts)


def test_artifact_written_when_cases_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run", "--cases", str(tmp_path / "missing.jsonl")])
    assert run.main() == 1
    artifact = next(tmp_path.glob("eval-*.json"))
    assert "FileNotFoundError" in json.loads(artifact.read_text())["error"]


def sse(*events):
    return "".join(f"event: {event}\ndata: {json.dumps(payload)}\n\n" for event, payload in events)


def test_sse_ttft_ignores_whitespace_and_total_excludes_diagnostics(monkeypatch):
    ticks = iter([1.0, 1.15, 1.20])
    monkeypatch.setattr(common, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))

    def handler(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, text=sse(
                ("status", {"phase": "retrieval_started"}), ("token", {"text": " "}),
                ("token", {"text": "ответ"}), ("done", {"status": "completed", "request_id": "1"}),
            ))
        return httpx.Response(200, json={"tools": [], "spans": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", case(message()), 1)
    sample = result["steps"][0]
    assert sample["success"]
    assert sample["ttft_ms"] == 150
    assert sample["duration_ms"] == 200


@pytest.mark.parametrize("http,stream,expected", [
    (200, sse(("token", {"text": "ok"}), ("done", {"status": "completed", "request_id": "1"})), True),
    (200, sse(("token", {"text": "ok"}), ("done", {"status": "limited", "request_id": "1"})), False),
    (200, sse(("token", {"text": "ok"}), ("done", {"status": "cancelled", "request_id": "1"})), False),
    (200, sse(("token", {"text": "ok"}), ("error", {}), ("done", {"status": "completed", "request_id": "1"})), False),
    (200, sse(("token", {"text": "ok"}), ("done", {"status": "completed", "request_id": "1"})).rstrip(), False),
    (200, sse(("token", {"text": ""}), ("done", {"status": "completed", "request_id": "1"})), False),
    (429, '{"detail":"busy"}', False),
])
def test_load_success_matches_stream_contract(http, stream, expected):
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(http, text=stream))) as client:
        sample = load._one(client, "http://app", 0, "load-x", "alice")
    assert sample["success"] is expected
    if http == 429:
        assert sample["http_body"] == stream


def test_load_keeps_separate_percentiles_and_excludes_warmup():
    rows = [
        {"warmup": True, "success": True, "ttft_ms": 1000, "duration_ms": 1000},
        {"warmup": False, "success": True, "ttft_ms": 10, "duration_ms": 20, "status": "completed", "http": 200},
        {"warmup": False, "success": False, "ttft_ms": None, "duration_ms": 40, "status": "limited", "http": 200},
    ]
    summary = load._summary(rows, 1, 4, {"name": "baseline"})
    assert (summary["count"], summary["success"], summary["success_rate"], summary["rps"]) == (2, 1, 0.5, 2)
    assert summary["ttft_p95"] == 10
    assert summary["total_p95"] == 39
    assert summary["client_total_success"]["p95_ms"] == 20
    assert summary["statuses"] == {"completed": 1, "limited": 1}


@pytest.mark.parametrize("interval", [0, 25])
def test_load_artifact_keeps_warmup_and_fetches_traces_after_samples(tmp_path, monkeypatch, interval):
    seen = []
    pauses = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"name": "baseline", "search_k": 4})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            return httpx.Response(200, text=sse(
                ("token", {"text": "OK"}),
                ("done", {"status": "completed", "request_id": body["conversation_id"], "index_version": "v1"}),
            ))
        if request.url.path.startswith("/api/traces/"):
            return httpx.Response(200, json={"llm_calls": [{"model": "fixture", "cost_usd": 0.0, "input_tokens": 10}]})
        raise AssertionError(request.url)

    real_client = httpx.Client
    monkeypatch.setattr(load.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(load.time, "sleep", pauses.append)
    monkeypatch.setattr(sys, "argv", [
        "load", "--count", "3", "--warmup", "1", "--artifact-dir", str(tmp_path),
        "--min-start-interval", str(interval),
    ])
    assert load.main() == 0
    artifact = json.loads(next(tmp_path.glob("load-*.json")).read_text(encoding="utf-8"))
    assert seen[:5] == ["/api/config", "/api/chat", "/api/chat", "/api/chat", "/api/chat"]
    assert len(artifact["warmup"]) == 1
    assert len(artifact["requests"]) == 3
    assert artifact["summary"]["input_tokens_recorded"] == 30
    assert artifact["summary"]["models_observed"] == ["fixture"]
    assert artifact["summary"]["index_versions_observed"] == ["v1"]
    assert artifact["metadata"]["server_config"]["search_k"] == 4
    assert artifact["metadata"]["parameters"]["min_start_interval_s"] == interval
    assert len(pauses) == (3 if interval else 0)


def test_eval_paces_chat_steps_across_repeats(tmp_path, monkeypatch):
    elapsed = 0.0
    starts = []

    def wait(seconds):
        nonlocal elapsed
        elapsed += seconds

    def handler(request):
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"name": "baseline", "search_k": 4})
        if request.url.path == "/api/chat":
            starts.append(elapsed)
            wait(2)
            return httpx.Response(200, text=sse(
                ("token", {"text": "OK"}),
                ("done", {"status": "completed", "request_id": "r"}),
            ))
        if request.url.path in {"/api/requests/r", "/api/traces/r"}:
            return httpx.Response(200, json={"spans": []})
        raise AssertionError(request.url)

    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(case(message(), message())) + "\n", encoding="utf-8")
    client = httpx.Client
    monkeypatch.setattr(run.httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(common, "time", SimpleNamespace(perf_counter=lambda: elapsed, sleep=wait))
    monkeypatch.setattr(sys, "argv", [
        "eval", "--cases", str(cases), "--artifact-dir", str(tmp_path), "--min-start-interval", "35",
    ])
    assert run.main() == 0
    assert starts == [0, 35, 70, 105]
    artifact = json.loads(next(tmp_path.glob("eval-*.json")).read_text(encoding="utf-8"))
    assert artifact["metadata"]["parameters"]["min_start_interval_s"] == 35
    assert [s["duration_ms"] for attempt in artifact["results"] for s in attempt["steps"]] == [2000] * 4


def test_retrieval_uses_first_real_search_rank_and_checks_visibility(monkeypatch):
    stale = {"document_id": "upload_limits", "version": 1}
    latest = {"document_id": "upload_limits", "version": 2}
    other = {"document_id": "deleted_retention", "version": 1}
    fake_steps(monkeypatch, [
        completed(trace={"spans": [
            {"name": "tool", "attributes": {"name": "get_ticket", "sources": [latest]}},
            {"name": "tool", "attributes": {"name": "search_knowledge", "sources": [stale], "ranked_hits": [other, latest]}},
            {"name": "tool", "attributes": {"name": "search_knowledge", "sources": [latest], "ranked_hits": [latest]}},
        ]}),
        completed(),
        completed(trace={}, trace_error="missing"),
    ])
    result = run.run_case(None, "", "", case(
        message(expected_sources=["upload_limits"]), message(), message(expected_sources=["upload_limits"]),
    ), 1, k=1)
    summary = quality.summarize([result], k=1)["retrieval"]
    assert summary["hit_at_k"] == {"hits": 0, "denominator": 2, "verified": 1, "unverified": 1, "rate": 0.0, "is_lower_bound": True}
    assert summary["delivered_hit_at_k"]["hits"] == 1
    assert summary["issues"]["stale"] == 2  # Устаревший выданный и удаленный в исходном ранжировании.


def test_dedicated_search_span_is_used_without_confusing_delivered_and_ranked():
    hit = {"document_id": "imported_upload_note", "version": 1, "chunk_id": "one"}
    omitted = {"document_id": "upload_limits", "version": 2, "chunk_id": "two"}
    result = completed(trace={"spans": [
        {"name": "tool", "attributes": {"name": "search_knowledge", "ok": True}},
        {"name": "search", "attributes": {"ok": True, "hits": [omitted, hit], "ranked_hits": [omitted, hit]}},
        {"name": "context", "attributes": {"tool_results": [{"name": "search_knowledge", "chunks": [hit]}]}},
    ]})
    row = quality.retrieval_for_step(
        message(expected_sources=["imported_upload_note"]), result, 1, quality.load_reference()
    )
    assert row["delivered_hit_at_k"] is True
    assert row["hit_at_k"] is False


def test_human_review_accepts_paraphrase_but_cannot_override_contract(monkeypatch):
    fake_steps(monkeypatch, [completed("Срок возврата составляет месяц.", error="чат завершился ошибкой")])
    result = run.run_case(None, "", "", case(message(required_facts=["30 дней"])), 1)
    review = {"workspace": result["workspace"], "step": 1, "completeness": 2,
              "grounding": None, "reviewer": "test", "reason": "Проверка импорта оценки"}
    quality.apply_reviews([result], [review])
    assert result["facts"][0]["present"] is False
    assert result["quality_pending"] == []
    assert result["quality"][0]["review"] == review
    assert result["verdict"] == "fail"


def test_verify_required_tool_arguments_and_result(monkeypatch):
    scenario = case(message(
        required_tools=["get_ticket"],
        required_tool_arguments={"get_ticket": {"ticket_id": "T100"}},
        required_tool_outcomes={"get_ticket": False},
    ))
    fake_steps(monkeypatch, [
        completed(tools=["get_ticket"], request={"tools": [
            {"name": "get_ticket", "ok": False, "arguments": {"ticket_id": "T200"}},
            {"name": "get_ticket", "ok": True, "arguments": {"ticket_id": "T100"}},
        ]}),
        completed(tools=["get_ticket"], request={"tools": [
            {"name": "get_ticket", "ok": False, "arguments": {"ticket_id": "T100"}},
        ]}),
    ])
    assert run.run_case(None, "", "", scenario, 1)["verdict"] == "fail"
    assert run.run_case(None, "", "", scenario, 2)["verdict"] == "pass"


def test_fault_discards_first_confirm_body_and_matches_ticket_from_snapshot():
    tickets, confirmations = [], []

    class UnreadableBody(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("Первое тело намеренно не должно читаться")

    def handler(request):
        if request.url.path == "/api/proposals":
            return httpx.Response(200, json=[{"proposal_id": "p1"}])
        if request.url.path == "/tickets":
            return httpx.Response(200, json=tickets)
        if request.url.path == "/api/proposals/p1/confirm":
            confirmations.append(json.loads(request.content))
            if not tickets:
                tickets.append({"ticket_id": "T1"})
                return httpx.Response(200, stream=UnreadableBody())
            return httpx.Response(200, json={"ticket_id": "T1", "created": False})
        raise AssertionError(request.url)

    steps = [
        {"operation": op, "user_id": "alice", "session": "s1", "proposal": "latest", "idempotency_key": "test"}
        for op in ("confirm_proposal", "repeat_confirmation")
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run.run_case(client, "http://app", "http://info", case(*steps, fault={"type": "lost_confirmation_response"}), 1)
    assert confirmations[0] == confirmations[1]
    assert result["verdict"] == "pass"
    assert result["steps"][0]["ticket_id"] is None
    assert result["steps"][0]["new_tickets"] == ["T1"]
    assert result["steps"][1]["ticket_id"] == "T1"
