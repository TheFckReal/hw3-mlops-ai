import threading

from app.settings import Settings, load_settings

_lock = threading.Lock()
_model = None
_model_name = ""


def _load(name: str):
    global _model, _model_name
    if _model is not None and _model_name == name:
        return _model
    from fastembed import TextEmbedding

    _model = TextEmbedding(model_name=name)
    _model_name = name
    return _model


def _normalize(vector) -> list[float]:
    values = [float(item) for item in vector]
    norm = sum(value * value for value in values) ** 0.5 or 1.0
    return [value / norm for value in values]


def embed_many(
    texts: list[str], dim: int | None = None, *, settings: Settings | None = None
) -> list[list[float]]:
    if not texts:
        return []
    settings = settings if settings is not None else load_settings()
    with _lock:
        raw = list(_load(settings.embedder).embed(texts))
    vectors = [_normalize(row) for row in raw]
    expected = dim if dim is not None else settings.embedding_dim
    for vector in vectors:
        if len(vector) != expected:
            raise ValueError(
                f"Модель вернула размерность {len(vector)}, в конфигурации указано {expected}"
            )
    return vectors


def embed(text: str, dim: int | None = None, *, settings: Settings | None = None) -> list[float]:
    return embed_many([text], dim, settings=settings)[0]


def warmup(*, settings: Settings | None = None) -> None:
    embed("проверка", settings=settings)
