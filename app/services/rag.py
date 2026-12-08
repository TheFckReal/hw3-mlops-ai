import asyncio
import hashlib
import json
import re
from pathlib import Path

from app.clients.embeddings import embed_many
from app.settings import Settings, load_settings

ROOT = Path(__file__).resolve().parents[2]
CHUNK_SIZE = 700
INDEX_FORMAT_VERSION = 1
INDEX_DOCUMENT_FIELDS = ("document_id", "version", "title", "text", "scope", "tenant_id", "status")

EXPANSIONS = (
    ("сто", "100"),
    ("истори", "версии"),
    ("корзин", "удаленные файлы восстановление"),
    ("ссылк", "публичные ссылки пароль"),
    ("sso", "saml единый вход"),
    ("saml", "единый вход business"),
    ("linux", "веб-интерфейс root tls клиент"),
    ("429", "лимит запросов retry-after"),
    ("очеред", "эскалация оператор"),
    ("загруз", "размер файла лимит"),
    ("миб", "размер файла лимит"),
)


def load_knowledge(path: Path | None = None) -> list[dict]:
    source = path or ROOT / "data" / "knowledge.jsonl"
    return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    if size <= 0:
        raise ValueError("размер фрагмента должен быть положительным")
    if len(text) <= size:
        return [text]
    parts: list[str] = []
    buffer = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not sentence:
            continue
        if buffer and len(buffer) + len(sentence) + 1 > size:
            parts.append(buffer)
            buffer = ""
        if len(sentence) > size:
            stop = ((len(sentence) - 1) // size) * size
            parts.extend(sentence[start:start + size] for start in range(0, stop, size))
            sentence = sentence[stop:]
        buffer = f"{buffer} {sentence}" if buffer else sentence
    if buffer:
        parts.append(buffer)
    return parts


def expand_query(text: str) -> str:
    lowered = text.lower()
    extra = [addition for needle, addition in EXPANSIONS if needle in lowered]
    if not extra:
        return text
    return f"{text} {' '.join(extra)}"


async def index_documents(
    repo,
    documents: list[dict],
    dim: int | None = None,
    *,
    settings: Settings | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> str:
    if chunk_size <= 0:
        raise ValueError("размер фрагмента должен быть положительным")
    settings = settings if settings is not None else load_settings()
    dim = dim if dim is not None else settings.embedding_dim
    documents = sorted(documents, key=lambda item: (item["document_id"], item["version"]))
    index_definition = {
        "format": INDEX_FORMAT_VERSION,
        "chunk_size": chunk_size,
        "embedder": settings.embedder,
        "embedding_dim": dim,
        "documents": [{key: document[key] for key in INDEX_DOCUMENT_FIELDS} for document in documents],
    }
    fingerprint = hashlib.sha256(
        json.dumps(index_definition, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    chunks = []
    for document in documents:
        for ordinal, part in enumerate(split_text(document["text"], chunk_size)):
            chunks.append(
                {
                    "chunk_id": f"{document['document_id']}:{document['version']}:{ordinal}",
                    "document_id": document["document_id"],
                    "version": document["version"],
                    "ordinal": ordinal,
                    "title": document["title"],
                    "body": part,
                    "scope": document["scope"],
                    "tenant_id": document["tenant_id"],
                    "active": document["status"] == "current",
                    "embed_text": f"{document['title']}\n{part}",
                }
            )
    if chunks:
        vectors = await asyncio.to_thread(
            embed_many, [chunk["embed_text"] for chunk in chunks], dim, settings=settings
        )
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk["embedding"] = vector
            del chunk["embed_text"]
    await repo.replace_chunks(chunks, fingerprint)
    return fingerprint


def can_read_chunk(chunk: dict, tenant_id: str, role: str) -> bool:
    if chunk["scope"] == "public":
        return True
    if tenant_id is None or chunk["tenant_id"] != tenant_id:
        return False
    if chunk["scope"] == "tenant":
        return True
    return chunk["scope"] == "operator" and role == "operator"
