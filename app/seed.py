import asyncio
import os
import sys

from app.services.rag import index_documents, load_knowledge
from app.storage.postgres_repo import PostgresRepo
from app.settings import load_settings


async def async_main() -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("DATABASE_URL не задан: индекс знаний не загружен", file=sys.stderr)
        return 1
    settings = load_settings()
    repo = PostgresRepo(url, settings.embedding_dim, settings=settings)
    await repo.ensure_schema()
    version = await index_documents(repo, load_knowledge(), settings=settings)
    print(f"index {version}: документы загружены, повтор не создает дубликаты chunk_id")
    return 0


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    sys.exit(main())
