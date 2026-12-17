from fastapi import APIRouter, Request

from app.config.settings import settings

router = APIRouter()


@router.get("/api", tags=["Root"])
async def root():
    """
    Service info. The demo UI is served at /.
    """

    return {
        "project": "MedSearch AI",
        "version": "1.0.0",
        "status": "running",
    }


@router.get("/health", tags=["Health"])
async def health(request: Request):
    """
    Liveness plus readiness: whether the query service is up, and which
    index version it serves.
    """
    service = getattr(request.app.state, "query_service", None)
    if service is None:
        return {
            "status": "degraded",
            "ready": False,
            "error": getattr(request.app.state, "startup_error", None),
        }

    manifest = service.manifest
    return {
        "status": "healthy",
        "ready": True,
        "index": None if manifest is None else {
            "version": manifest.version,
            "documents": len(manifest.documents),
            "chunks": manifest.chunk_count,
            "embedding_model": manifest.embedding_model,
            "chunker": manifest.chunker.name,
        },
        "default_mode": service.default_mode,
        "models": {
            "llm": f"{settings.llm_provider}/{settings.llm_model}",
            "reranker": settings.reranker_model,
        },
        "tracing": getattr(request.app.state, "tracing_enabled", False),
        "llm_cache": bool(settings.llm_cache_dir),
    }