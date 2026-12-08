from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from prometheus_fastapi_instrumentator import Instrumentator


def instrument(application: FastAPI) -> None:
    """Снимает HTTP-метрики и отдает их на /metrics.

    У каждого приложения свой реестр: тесты создают несколько FastAPI
    в одном процессе, а общий реестр не принимает повторные имена.
    """
    Instrumentator(
        registry=CollectorRegistry(),
        excluded_handlers=["^/metrics$", "^/health$"],
    ).instrument(application).expose(application, include_in_schema=False)
