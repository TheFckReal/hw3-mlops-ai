import hashlib
import json
import os
import threading
from pathlib import Path


class IdempotencyConflict(Exception):
    pass


class UnknownService(Exception):
    pass


class StateStore:
    """Файл service_state.json — источник истины. Запись атомарная."""

    def __init__(self, path: Path, seed_path: Path):
        self.path = path
        self.seed_path = seed_path
        self._lock = threading.Lock()

    def seed(self) -> str:
        """Копирует выданные данные, только если рабочего файла еще нет."""
        with self._lock:
            return self._ensure_file()

    def ticket_count(self) -> int:
        with self._lock:
            return len(self._read()["tickets"])

    def account(self, tenant_id: str) -> dict | None:
        with self._lock:
            state = self._read()
        for account in state["accounts"]:
            if account["tenant_id"] == tenant_id:
                return dict(account)
        return None

    def service_status(self, service_id: str, region: str) -> dict | None:
        with self._lock:
            state = self._read()
        if not self._known_service(state, service_id):
            raise UnknownService(service_id)
        for item in state["service_statuses"]:
            if item["service_id"] == service_id and item["region"] == region:
                return dict(item)
        return None

    def ticket(self, ticket_id: str) -> dict | None:
        with self._lock:
            state = self._read()
        return self._find(state, ticket_id)

    def all_tickets(self) -> list[dict]:
        with self._lock:
            return [dict(ticket) for ticket in self._read()["tickets"]]

    def create_ticket(
        self,
        *,
        user_id: str,
        tenant_id: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
    ) -> tuple[dict, bool]:
        fingerprint = _fingerprint(
            {
                "service_id": service_id,
                "subject": subject,
                "description": description,
                "priority": priority,
            }
        )
        with self._lock:
            state = self._read()
            if not self._known_service(state, service_id):
                raise UnknownService(service_id)
            state.setdefault("idempotency", [])
            for record in state["idempotency"]:
                if record["user_id"] == user_id and record["key"] == idempotency_key:
                    ticket = self._find(state, record["ticket_id"])
                    # Старые записи не содержали tenant; его можно взять из обращения.
                    owner = record.get("tenant_id") or (ticket or {}).get("tenant_id")
                    if owner is not None and owner != tenant_id:
                        continue
                    if record["fingerprint"] != fingerprint:
                        raise IdempotencyConflict(idempotency_key)
                    if ticket is None or ticket["tenant_id"] != tenant_id or ticket["user_id"] != user_id:
                        raise IdempotencyConflict(idempotency_key)
                    return ticket, False
            ticket = {
                "ticket_id": self._next_id(state),
                "user_id": user_id,
                "tenant_id": tenant_id,
                "service_id": service_id,
                "subject": subject,
                "description": description,
                "priority": priority,
                "status": "open",
            }
            state["tickets"].append(ticket)
            state["idempotency"].append(
                {
                    "user_id": user_id,
                    "tenant_id": tenant_id,
                    "key": idempotency_key,
                    "fingerprint": fingerprint,
                    "ticket_id": ticket["ticket_id"],
                }
            )
            self._write(state)
            return dict(ticket), True

    def _ensure_file(self) -> str:
        if self.path.exists():
            return "kept"
        if not self.seed_path.is_file():
            raise FileNotFoundError(f"нет исходного файла {self.seed_path}")
        self._write(json.loads(self.seed_path.read_text(encoding="utf-8")))
        return "created"

    def _read(self) -> dict:
        self._ensure_file()
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    @staticmethod
    def _known_service(state: dict, service_id: str) -> bool:
        return any(item["service_id"] == service_id for item in state["service_statuses"])

    @staticmethod
    def _find(state: dict, ticket_id: str) -> dict | None:
        for ticket in state["tickets"]:
            if ticket["ticket_id"] == ticket_id:
                return dict(ticket)
        return None

    @staticmethod
    def _next_id(state: dict) -> str:
        numbers = []
        for ticket in state["tickets"]:
            raw = str(ticket["ticket_id"])
            if raw.startswith("T") and raw[1:].isdigit():
                numbers.append(int(raw[1:]))
        return f"T{(max(numbers) if numbers else 0) + 1}"


def _fingerprint(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()
