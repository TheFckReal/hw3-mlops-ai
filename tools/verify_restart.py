"""Проверка сохранности диалога при остановке и запуске стека Compose."""

import argparse
import shlex
import subprocess
from uuid import uuid4

import httpx

from eval.common import TIMEOUT, auth, chat, fetch_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose", default="docker compose")
    parser.add_argument("--base-url", default="http://localhost:8453")
    args = parser.parse_args()
    compose = shlex.split(args.compose)
    base = args.base_url.rstrip("/")
    workspace = f"restart-{uuid4().hex}"
    body = {"conversation_id": "demo", "workspace": workspace, "idempotency_key": "before", "text": "Привет!"}

    with httpx.Client(timeout=TIMEOUT) as client:
        before = chat(client, base, "alice", body)
        assert before["success"], before["error"]
        request_id = before["request_id"]
        print(f"До остановки: workspace={workspace}, request_id={request_id}", flush=True)

    subprocess.run([*compose, "down"], check=True)
    subprocess.run([*compose, "up", "-d", "--wait"], check=True)

    with httpx.Client(timeout=TIMEOUT) as client:
        saved = client.get(f"{base}/api/requests/{request_id}", headers=auth("alice"))
        saved.raise_for_status()
        assert saved.json()["answer"] == before["answer"]
        replay = chat(client, base, "alice", body)
        assert replay["success"], replay["error"]
        assert (replay["request_id"], replay["answer"]) == (request_id, before["answer"])
        followup = chat(client, base, "alice", {**body, "idempotency_key": "after", "text": "Спасибо!"})
        assert followup["success"], followup["error"]
        trace, error = fetch_trace(client, base, "alice", followup["request_id"])
        assert error is None, error
        history = [
            item for span in trace["spans"] if span["name"] == "context"
            for item in span["attributes"].get("history", [])
        ]
        assert {"user", "assistant"} <= {item["role"] for item in history if item["request_id"] == request_id}
        print(f"После запуска: сохранены ответ, replay и оба сообщения в истории; "
              f"request_id={request_id}, followup={followup['request_id']}")


if __name__ == "__main__":
    main()
