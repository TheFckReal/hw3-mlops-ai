"""Проверка приложения, его зависимостей и отдельно доступности LLM."""

import os
import sys

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env() -> None:
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def check_http(name: str, url: str) -> bool:
    try:
        response = httpx.get(url, timeout=5)
    except httpx.HTTPError as exc:
        print(f"{name}: недоступен ({type(exc).__name__})")
        return False
    if response.is_success:
        print(f"{name}: {response.text}")
        return True
    print(f"{name}: HTTP {response.status_code} {response.text}")
    return False


def check_llm() -> bool:
    base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    if not base or not key:
        print("llm: не настроен (нужны LLM_BASE_URL и LLM_API_KEY в .env)")
        return False
    try:
        response = httpx.get(
            f"{base}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        print(f"llm: HTTP {exc.response.status_code} от настроенного провайдера")
        return False
    except httpx.HTTPError as exc:
        print(f"llm: недоступен ({type(exc).__name__})")
        return False
    names = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
    if model and model not in names:
        print(f"llm: API отвечает, но модели {model} нет в списке")
        return False
    print(f"llm: доступен, модель {model or 'задана ключом'}")
    return True


def main() -> int:
    load_env()
    ok = True
    ok &= check_http("app", "http://localhost:8453/health")
    ok &= check_http("domain-api", "http://localhost:8454/health")
    ok &= check_llm()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
