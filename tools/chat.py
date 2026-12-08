"""Минимальный клиент потокового ответа."""

import json
import os
import sys
import uuid

import httpx


def main() -> int:
    text = " ".join(sys.argv[1:]).strip() or input("> ")
    token = os.environ.get("TOKEN", "dev-student")
    with httpx.stream(
        "POST",
        os.environ.get("APP_URL", "http://localhost:8453") + "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"conversation_id": "cli", "text": text, "idempotency_key": uuid.uuid4().hex},
        timeout=60,
    ) as response:
        response.raise_for_status()
        event = "message"
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "token":
                print(json.loads(line.split(":", 1)[1])["text"], end="", flush=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
