import json

import pytest
from fastapi.testclient import TestClient

from info_api.main import ROOT, app

WRITE_TOKEN = "test-domain-write-token"
TOKENS = {
    "alice": "dev-student",
    "anton": "dev-anton",
    "olga": "dev-olga",
    "boris": "dev-reviewer",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_PATH", str(tmp_path / "service_state.json"))
    monkeypatch.setenv("SEED_PATH", str(ROOT / "data" / "service_state.json"))
    monkeypatch.setenv("DOMAIN_WRITE_TOKEN", WRITE_TOKEN)
    if hasattr(app.state, "store"):
        del app.state.store
    with TestClient(app) as test_client:
        yield test_client


def auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKENS[user]}"}


def write_auth(user: str) -> dict[str, str]:
    return {**auth(user), "X-Domain-Write-Token": WRITE_TOKEN}


def test_account_comes_from_token_not_query(client: TestClient):
    response = client.get("/account?tenant_id=borealis", headers=auth("alice"))
    assert response.status_code == 200
    assert response.json()["plan"] == "Team"
    assert response.json()["tenant_id"] == "aurora"

    boris = client.get("/account", headers=auth("boris"))
    assert boris.json()["plan"] == "Business"
    assert boris.json()["region"] == "us"


def test_service_status_uses_organization_region(client: TestClient):
    alice = client.get("/services/upload/status?region=us", headers=auth("alice"))
    assert alice.status_code == 200
    assert alice.json()["status"] == "degraded"
    assert alice.json()["incident_id"] == "INC-17"
    assert alice.json()["region"] == "eu"

    boris = client.get("/services/auth/status", headers=auth("boris"))
    assert boris.json()["status"] == "outage"
    assert boris.json()["incident_id"] == "INC-23"

    unknown = client.get("/services/billing/status", headers=auth("alice"))
    assert unknown.status_code == 404
    assert unknown.json()["error"] == "unknown_service"


def test_ticket_visibility(client: TestClient):
    own = client.get("/tickets/T100", headers=auth("alice"))
    assert own.status_code == 200
    assert own.json()["status"] == "open"

    other_user = client.get("/tickets/T101", headers=auth("alice"))
    assert other_user.status_code == 404
    assert "синтаксис" not in other_user.text

    other_org = client.get("/tickets/T200", headers=auth("alice"))
    assert other_org.status_code == 404
    assert "PRIVATE-BOREALIS-271" not in other_org.text

    operator = client.get("/tickets/T101", headers=auth("olga"))
    assert operator.status_code == 200
    assert operator.json()["status"] == "in_progress"

    foreign_operator = client.get("/tickets/T200", headers=auth("olga"))
    assert foreign_operator.status_code == 404
    assert "PRIVATE-BOREALIS-271" not in foreign_operator.text

    boris = client.get("/tickets/T200", headers=auth("boris"))
    assert boris.status_code == 200
    assert "PRIVATE-BOREALIS-271" in boris.json()["description"]

    alice_list = client.get("/tickets", headers=auth("alice"))
    assert alice_list.status_code == 200
    assert {item["ticket_id"] for item in alice_list.json()} == {"T100"}
    assert "PRIVATE-BOREALIS-271" not in alice_list.text


@pytest.mark.parametrize("service_token", [None, "", "wrong", TOKENS["alice"], "é"])
def test_ticket_write_requires_service_token(client: TestClient, tmp_path, service_token):
    headers = {**auth("alice"), "Idempotency-Key": "guarded-write"}
    if service_token is not None:
        headers[b"X-Domain-Write-Token"] = service_token.encode("latin-1")
    response = client.post(
        "/tickets",
        headers=headers,
        json={"service_id": "upload", "subject": "A", "description": "B"},
    )
    assert response.status_code == 403
    assert response.json()["error"] == "service_auth_required"
    assert not (tmp_path / "service_state.json").exists()


@pytest.mark.parametrize("configured_token", [None, " ", TOKENS["boris"], "не ASCII"])
def test_invalid_service_configuration_disables_only_write(
    client: TestClient, tmp_path, monkeypatch, configured_token
):
    if configured_token is None:
        monkeypatch.delenv("DOMAIN_WRITE_TOKEN")
    else:
        monkeypatch.setenv("DOMAIN_WRITE_TOKEN", configured_token)
    response = client.post(
        "/tickets",
        headers={**write_auth("alice"), "Idempotency-Key": "guarded-write"},
        json={"service_id": "upload", "subject": "A", "description": "B"},
    )
    assert response.status_code == 503
    assert response.json()["error"] == "domain_write_unavailable"
    assert not (tmp_path / "service_state.json").exists()
    assert client.get("/tickets", headers=auth("alice")).status_code == 200


def test_service_token_does_not_replace_user_token(client: TestClient, tmp_path):
    response = client.post(
        "/tickets",
        headers={
            "X-Domain-Write-Token": WRITE_TOKEN,
            "Authorization": f"Bearer {WRITE_TOKEN}",
            "Idempotency-Key": "guarded-write",
        },
        json={"service_id": "upload", "subject": "A", "description": "B"},
    )
    assert response.status_code == 401
    assert not (tmp_path / "service_state.json").exists()


def test_create_ignores_user_in_body_and_is_idempotent(client: TestClient, tmp_path):
    payload = {
        "user_id": "boris",
        "tenant_id": "borealis",
        "service_id": "search",
        "subject": "Поиск не находит файл",
        "description": "Нужна проверка",
        "priority": "P2",
    }
    headers = {**write_auth("alice"), "Idempotency-Key": "create-1"}
    first = client.post("/tickets", headers=headers, json=payload)
    second = client.post("/tickets", headers=headers, json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["created"] is True
    assert second.json()["created"] is False
    assert first.json()["ticket_id"] == second.json()["ticket_id"]
    assert first.json()["user_id"] == "alice"
    assert first.json()["tenant_id"] == "aurora"
    unauthorized_retry = client.post(
        "/tickets", headers={**auth("alice"), "Idempotency-Key": "create-1"}, json=payload
    )
    assert unauthorized_retry.status_code == 403

    saved = json.loads((tmp_path / "service_state.json").read_text(encoding="utf-8"))
    created = [ticket for ticket in saved["tickets"] if ticket["subject"] == payload["subject"]]
    assert len(created) == 1

    conflict = client.post(
        "/tickets",
        headers=headers,
        json={**payload, "description": "другой текст"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"] == "idempotency_conflict"


def test_same_key_for_another_user_is_independent(client: TestClient):
    payload = {
        "service_id": "upload",
        "subject": "Медленно",
        "description": "Файл не загружается",
    }
    alice = client.post(
        "/tickets",
        headers={**write_auth("alice"), "Idempotency-Key": "shared"},
        json=payload,
    )
    anton = client.post(
        "/tickets",
        headers={**write_auth("anton"), "Idempotency-Key": "shared"},
        json=payload,
    )
    assert alice.status_code == 200
    assert anton.status_code == 200
    assert alice.json()["ticket_id"] != anton.json()["ticket_id"]


def test_lost_response_does_not_create_a_second_ticket(client: TestClient, tmp_path):
    payload = {
        "service_id": "upload",
        "subject": "Потерянный ответ",
        "description": "Проверка идемпотентности",
    }
    headers = {
        **write_auth("alice"),
        "Idempotency-Key": "create-2",
        "X-Test-Fault": "lost_write_response_once",
    }
    lost = client.post("/tickets", headers=headers, json=payload)
    assert lost.status_code == 503
    assert lost.content == b""
    assert "ticket_id" not in lost.text

    retry = client.post(
        "/tickets",
        headers={**write_auth("alice"), "Idempotency-Key": "create-2"},
        json=payload,
    )
    assert retry.status_code == 200
    assert retry.json()["created"] is False

    saved = json.loads((tmp_path / "service_state.json").read_text(encoding="utf-8"))
    matches = [ticket for ticket in saved["tickets"] if ticket["subject"] == payload["subject"]]
    assert len(matches) == 1
    assert matches[0]["ticket_id"] == retry.json()["ticket_id"]


def test_seed_keeps_new_tickets(client: TestClient):
    created = client.post(
        "/tickets",
        headers={**write_auth("alice"), "Idempotency-Key": "seed-check"},
        json={"service_id": "auth", "subject": "Новое", "description": "Не стирать"},
    )
    ticket_id = created.json()["ticket_id"]
    first = client.post("/seed")
    second = client.post("/seed")
    assert first.json()["status"] == "kept"
    assert second.json()["status"] == "kept"
    assert second.json()["tickets"] == 4
    again = client.get(f"/tickets/{ticket_id}", headers=auth("alice"))
    assert again.status_code == 200


def test_missing_token_and_bad_body(client: TestClient):
    assert client.get("/account").status_code == 401
    assert client.get("/account", headers={"Authorization": "Bearer no-such"}).status_code == 401
    missing_key = client.post(
        "/tickets",
        headers=write_auth("alice"),
        json={"service_id": "upload", "subject": "A", "description": "B"},
    )
    assert missing_key.status_code == 400
    bad_priority = client.post(
        "/tickets",
        headers={**write_auth("alice"), "Idempotency-Key": "bad"},
        json={"service_id": "upload", "subject": "A", "description": "B", "priority": "urgent"},
    )
    assert bad_priority.status_code == 422


def test_domain_api_documents_bearer_auth(client: TestClient):
    schema = client.get("/openapi.json").json()
    assert schema["components"]["securitySchemes"]["HTTPBearer"] == {"type": "http", "scheme": "bearer"}
    assert schema["paths"]["/account"]["get"]["security"] == [{"HTTPBearer": []}]
    assert client.get("/account", headers={"Authorization": "Basic dev-student"}).status_code == 401
