"""
FastAPI application.

    uvicorn app.main:app

Startup loads the current index (building it from data/raw if there is
none), the reranker and the LLM client once; requests reuse them. If
startup fails, the app still starts so /health can report why, and
/query answers 503.

Observability (docs/observability.md): every request gets an
X-Request-ID that appears in all its log lines and its trace; Prometheus
metrics are served at /metrics; Langfuse tracing is on when its keys
are set.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import api_router
from app.config.settings import settings
from app.core import setup_logging
from app.core.timing import add_stage_listener, remove_stage_listener
from app.observability.context import REQUEST_ID_HEADER, new_request_id, request_context
from app.observability.metrics import Metrics, default_metrics
from app.observability.tracing import Tracer, build_tracer, set_tracer
from app.services.documents import DocumentService
from app.services.query import QueryService

setup_logging()

# transformers warns on every cross-encoder call about an argument
# sentence-transformers still passes; it is noise in the server log.
warnings.filterwarnings("ignore", message=".*encoder_attention_mask.*", category=FutureWarning)

WEB_DIR = Path(__file__).parent / "web"

logger = logging.getLogger(__name__)

ServiceFactory = Callable[[], QueryService]


def _route_template(request: Request) -> str:
    """
    The matched route's path template ("/query"), never the raw path, so
    metrics have one series per endpoint and no user input in labels.
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if path:
        return path
    if request.url.path.startswith("/static/"):
        return "/static"
    return "unmatched"


def create_app(
    service_factory: ServiceFactory | None = None,
    *,
    metrics: Metrics | None = None,
    tracer: Tracer | None = None,
    metrics_enabled: bool | None = None,
) -> FastAPI:
    """
    Build the app. Tests pass a factory returning a fake QueryService,
    a fresh Metrics and a fake tracer.
    """
    metrics = metrics or default_metrics()
    serve_metrics = settings.metrics_enabled if metrics_enabled is None else metrics_enabled

    if service_factory is None:

        def service_factory() -> QueryService:
            from app.bootstrap import build_query_service

            return build_query_service(settings, metrics=metrics)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting MedSearch AI...")
        active_tracer = tracer or build_tracer(settings)
        previous_tracer = set_tracer(active_tracer)
        add_stage_listener(metrics.observe_stage)

        app.state.query_service = None
        app.state.document_service = None
        app.state.startup_error = None
        app.state.tracing_enabled = active_tracer.enabled
        app.state.eval_summary_path = settings.eval_summary_path
        try:
            app.state.query_service = service_factory()
            manifest = app.state.query_service.manifest
            metrics.set_index(manifest)
            app.state.document_service = DocumentService(Path(settings.raw_data_dir), manifest)
        except Exception as exc:  # keep serving /health with the reason
            logger.exception("Startup failed; /query will return 503.")
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
        try:
            yield
        finally:
            logger.info("Shutting down MedSearch AI...")
            active_tracer.flush()
            remove_stage_listener(metrics.observe_stage)
            set_tracer(previous_tracer)

    app = FastAPI(
        title="MedSearch AI",
        description="Agentic Retrieval-Augmented Generation for Medical Question Answering",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(api_router)

    if WEB_DIR.is_dir():
        # The demo UI: static files, no build step.
        app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

        @app.get("/", include_in_schema=False)
        def demo_ui() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    if serve_metrics:

        @app.get("/metrics", include_in_schema=False)
        def prometheus_metrics() -> Response:
            return Response(metrics.render(), media_type=metrics.content_type)

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        request_id = new_request_id(request.headers.get(REQUEST_ID_HEADER))
        with request_context(request_id):
            start = time.perf_counter()
            status = 500
            try:
                response = await call_next(request)
                status = response.status_code
            finally:
                elapsed = time.perf_counter() - start
                route = _route_template(request)
                metrics.observe_request(request.method, route, status, elapsed)
                logger.info(
                    "%s %s %s %.1fms",
                    request.method,
                    route,
                    status,
                    elapsed * 1000,
                    extra={
                        "method": request.method,
                        "route": route,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 1),
                    },
                )
            response.headers[REQUEST_ID_HEADER] = request_id
            return response

    return app


app = create_app()
