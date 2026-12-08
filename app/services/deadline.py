"""Единый срок обработки запроса."""

import asyncio
import time


def _now() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


class Deadline:
    def __init__(self, seconds: float, *, started: float | None = None):
        self.started = _now() if started is None else started
        self.end = self.started + seconds

    def remaining(self) -> float:
        return max(0.0, self.end - _now())

    def expired(self) -> bool:
        return self.remaining() <= 0
