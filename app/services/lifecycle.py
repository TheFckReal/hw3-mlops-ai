"""Завершение работы ресурсов, созданных приложением."""

from contextlib import asynccontextmanager


def lifespan_for(domain, initialize=None):
    @asynccontextmanager
    async def lifespan(_app):
        try:
            if initialize is not None:
                await initialize()
            yield
        finally:
            if domain is not None:
                await domain.aclose()

    return lifespan
