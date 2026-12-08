import os

import httpx


# Совместимость с существующей фабрикой ресурсов; транспорт теперь асинхронный.
SyncASGITransport = httpx.ASGITransport


class DomainClient:
    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(base_url=base_url, transport=transport, timeout=10)

    async def close(self) -> None:
        await self._client.aclose()

    async def aclose(self) -> None:
        await self.close()

    def _headers(self, token: str, workspace: str, extra: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {token}"}
        if workspace:
            headers["X-Workspace"] = workspace
        if extra:
            headers.update(extra)
        return headers

    async def get_json(
        self, method: str, path: str, token: str, workspace: str, body: dict | None = None,
        *, timeout: float = 10,
    ) -> dict:
        try:
            response = await self._client.request(
                method,
                path,
                json=body,
                headers=self._headers(token, workspace),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            return {"ok": False, "error": "domain_unavailable", "message": type(exc).__name__}
        return _payload(response)

    async def create_ticket(self, token: str, workspace: str, body: dict, key: str, fault: bool) -> dict:
        write_token = os.environ.get("DOMAIN_WRITE_TOKEN", "").strip()
        if not write_token or not write_token.isascii() or not write_token.isprintable():
            return {
                "ok": False,
                "status": 503,
                "error": "domain_write_unavailable",
                "message": "Сервис записи обращений не настроен",
                "attempts": [],
            }
        headers = {"Idempotency-Key": key, "X-Domain-Write-Token": write_token}
        if fault:
            headers["X-Test-Fault"] = "lost_write_response_once"
        first = await self._post_ticket(token, workspace, body, headers)
        attempts = [first.status_code if first is not None else 0]
        # Отсутствие ответа и ошибки сервера не доказывают, что запись не состоялась.
        # Повтор допустим только с тем же устойчивым ключом.
        if first is None or first.status_code >= 500:
            headers.pop("X-Test-Fault", None)
            first = await self._post_ticket(token, workspace, body, headers)
            attempts.append(first.status_code if first is not None else 0)
        if first is None:
            return {"ok": False, "error": "domain_unavailable", "message": "нет ответа", "attempts": attempts}
        result = _payload(first)
        result["attempts"] = attempts
        return result

    async def _post_ticket(self, token: str, workspace: str, body: dict, headers: dict) -> httpx.Response | None:
        try:
            return await self._client.post(
                "/tickets",
                json=body,
                headers=self._headers(token, workspace, headers),
            )
        except httpx.HTTPError:
            return None


def _payload(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except Exception:
        body = {"message": response.text}
    if response.status_code >= 400:
        return {
            "ok": False,
            "status": response.status_code,
            "error": body.get("error", "http_error") if isinstance(body, dict) else "http_error",
            "message": body.get("message", "") if isinstance(body, dict) else response.text,
        }
    return {"ok": True, "data": body}
