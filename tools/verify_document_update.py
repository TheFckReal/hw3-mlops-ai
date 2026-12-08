"""Проверка обновления поискового индекса в отдельной схеме PostgreSQL."""

import asyncio
import os
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.clients.embeddings import embed
from app.services.rag import index_documents
from app.settings import load_settings
from app.storage.postgres_repo import PostgresRepo


async def main():
    url = os.environ["DATABASE_URL"]
    settings = load_settings()
    schema = f"demo_index_{uuid4().hex}"
    identifier = sql.Identifier(schema)
    document = {
        "document_id": "demo_upload_limit", "version": 1, "title": "Лимит файла для демо",
        "text": "Максимальный размер файла — 200 МиБ.", "scope": "public",
        "tenant_id": None, "status": "current",
    }
    vector = await asyncio.to_thread(embed, document["title"], settings=settings)
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            scoped = make_conninfo(url, options=f"-c search_path={schema},public")
            repo = PostgresRepo(scoped, settings.embedding_dim, settings=settings)
            await repo.ensure_schema()
            first = await index_documents(repo, [document], settings=settings)
            updated = {**document, "version": 2, "text": "Максимальный размер файла — 300 МиБ."}
            before = await repo.search(vector, "aurora", "user", 4)
            second = await index_documents(
                repo, [{**document, "status": "outdated"}, updated], settings=settings,
            )
            after = await repo.search(vector, "aurora", "user", 4)
            before_ids, after_ids = ([hit["chunk_id"] for hit in row["hits"]] for row in (before, after))
            print(f"{first}: {before_ids} -> {second}: {after_ids}")
            assert first != second
            assert before_ids == ["demo_upload_limit:1:0"]
            assert after_ids == ["demo_upload_limit:2:0"]
            assert "300 МиБ" in after["hits"][0]["text"]
            assert after["index_version"] == second
        finally:
            await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


if __name__ == "__main__":
    asyncio.run(main())
