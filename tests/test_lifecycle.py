import asyncio

from fastapi.testclient import TestClient

from app.clients.llm import ScriptedLLM
from app.main import create_app
from app.services.lifecycle import lifespan_for
from app.storage.repo import MemoryRepo


def test_lifespan_closes_owned_domain_client():
    class Domain:
        closed = False

        async def aclose(self):
            self.closed = True

    domain = Domain()

    async def run():
        async with lifespan_for(domain)(None):
            assert not domain.closed
        assert domain.closed

    asyncio.run(run())


def test_app_closes_only_its_own_domain_client(monkeypatch):
    class Domain:
        closed = False

        async def aclose(self):
            self.closed = True

    owned = Domain()
    monkeypatch.setattr("app.main.build_domain", lambda: owned)
    with TestClient(create_app(repo=MemoryRepo(), llm=ScriptedLLM())):
        assert not owned.closed
    assert owned.closed

    injected = Domain()
    with TestClient(create_app(repo=MemoryRepo(), domain=injected, llm=ScriptedLLM())):
        pass
    assert not injected.closed


def test_lifespan_initializes_and_closes_after_startup_failure():
    class Domain:
        closed = False

        async def aclose(self):
            self.closed = True

    domain = Domain()

    async def initialize():
        raise ValueError("startup failed")

    async def run():
        try:
            async with lifespan_for(domain, initialize)(None):
                raise AssertionError("startup should have failed")
        except ValueError as exc:
            assert str(exc) == "startup failed"
        assert domain.closed

    asyncio.run(run())
