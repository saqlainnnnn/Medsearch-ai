"""
FastAPI application.

    uvicorn app.main:app

Startup loads the current index (building it from data/raw if there is
none), the reranker and the LLM client once; requests reuse them. If
startup fails, the app still starts so /health can report why, and
/query answers 503.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api import api_router
from app.core import setup_logging
from app.services.query import QueryService

setup_logging()

logger = logging.getLogger(__name__)

ServiceFactory = Callable[[], QueryService]


def default_service_factory() -> QueryService:
    from app.bootstrap import build_query_service
    from app.config.settings import settings

    return build_query_service(settings)


def create_app(service_factory: ServiceFactory = default_service_factory) -> FastAPI:
    """
    Build the app. Tests pass a factory returning a fake QueryService.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting MedSearch AI...")
        app.state.query_service = None
        app.state.startup_error = None
        try:
            app.state.query_service = service_factory()
        except Exception as exc:  # keep serving /health with the reason
            logger.exception("Startup failed; /query will return 503.")
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
        yield
        logger.info("Shutting down MedSearch AI...")

    app = FastAPI(
        title="MedSearch AI",
        description="Agentic Retrieval-Augmented Generation for Medical Question Answering",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(api_router)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        logger.info(
            "%s %s | %s | %.3f sec",
            request.method,
            request.url.path,
            response.status_code,
            time.perf_counter() - start,
        )
        return response

    return app


app = create_app()
