"""Идемпотентная загрузка начального состояния domain API."""

import sys

import httpx

URL = "http://localhost:8454/seed"


def main() -> int:
    try:
        response = httpx.post(URL, timeout=5)
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPError as exc:
        print(f"domain-api недоступен ({type(exc).__name__}). Сначала выполните make up.")
        return 1
    print(
        f"domain-api: {body['status']}, обращений в состоянии: {body['tickets']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
