"""Общий срок HTTP-запроса, включая отправку потокового ответа."""

import asyncio

from starlette.responses import JSONResponse


class ChatDeadlineMiddleware:
    def __init__(self, app, seconds: float):
        self.app = app
        self.seconds = seconds

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received_at = asyncio.get_running_loop().time()
        scope.setdefault("state", {})["received_at"] = received_at
        if scope["method"] != "POST" or scope["path"] != "/api/chat":
            await self.app(scope, receive, send)
            return

        started = False

        async def send_response(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        timeout = asyncio.timeout_at(received_at + self.seconds)
        try:
            async with timeout:
                await self.app(scope, receive, send_response)
        except TimeoutError:
            if not timeout.expired():
                raise
            # Даем короткий срок на отправку ошибки, не удерживая запрос
            # бесконечно, если клиент перестал читать.
            error_timeout = asyncio.timeout(0.1)
            try:
                async with error_timeout:
                    if not started:
                        response = JSONResponse({"detail": "request_deadline_exceeded"}, status_code=504)
                        await response(scope, receive, send)
                    else:
                        await send({
                            "type": "http.response.body",
                            "body": b'event: error\r\ndata: {"error":"request_deadline_exceeded"}\r\n\r\n',
                            "more_body": False,
                        })
            except TimeoutError:
                if not error_timeout.expired():
                    raise
