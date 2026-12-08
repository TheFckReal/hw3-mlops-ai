from pathlib import Path

from info_api.store import StateStore


def test_ticket_replay_never_crosses_tenants_even_for_legacy_rows(tmp_path):
    seed = Path(__file__).resolve().parents[1] / "data" / "service_state.json"
    store = StateStore(tmp_path / "state.json", seed)
    ticket_data = dict(
        user_id="same-user", service_id="upload", subject="subject",
        description="description", priority="P3", idempotency_key="same-key",
    )
    first, created = store.create_ticket(tenant_id="aurora", **ticket_data)
    assert created
    legacy = store._read()
    legacy["idempotency"][-1].pop("tenant_id")
    store._write(legacy)
    second, created = store.create_ticket(tenant_id="borealis", **ticket_data)
    assert created
    assert second["ticket_id"] != first["ticket_id"]
    assert store.create_ticket(tenant_id="aurora", **ticket_data) == (first, False)
    assert store.create_ticket(tenant_id="borealis", **ticket_data) == (second, False)
