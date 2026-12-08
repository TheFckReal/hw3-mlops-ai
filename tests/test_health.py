from fastapi.testclient import TestClient

from app.main import app as agent_app
from info_api.main import app as domain_app


def test_domain_health_ok():
    response = TestClient(domain_app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics_are_exposed():
    for application in (domain_app, agent_app):
        response = TestClient(application).get("/metrics")
        assert response.status_code == 200
        assert "http_requests_total" in response.text


def test_app_health_without_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    response = TestClient(agent_app).get("/health")
    assert response.status_code == 503
    assert response.json()["detail"]["postgres"] == "DATABASE_URL не задан"
