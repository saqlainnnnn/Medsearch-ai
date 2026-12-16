from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/", tags=["Root"])
async def root():
    """
    Root endpoint.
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
    }