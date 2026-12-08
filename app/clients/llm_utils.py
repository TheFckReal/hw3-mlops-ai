import json
import time


def wire_size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _estimate(value) -> int:
    """Модель-независимая оценка, не гарантия числа токенов."""
    size = len(value.encode()) if isinstance(value, str) else wire_size(value)
    return (size + 3) // 4


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
