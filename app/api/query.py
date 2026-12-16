from __future__ import annotations

import logging
import math

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.schemas.api import QueryRequest, QueryResponse
from app.services.query import QueryService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Query"])


def get_query_service(request: Request) -> QueryService:
    """
    The QueryService built at startup. 503 if startup could not build it
    (e.g. no index and no source PDFs), so the API still serves /health.
    """
    service = getattr(request.app.state, "query_service", None)
    if service is None:
        reason = getattr(request.app.state, "startup_error", None) or "not ready"
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Query service unavailable: {reason}")
    return service


@router.post("/query", response_model=QueryResponse)
def query(
    body: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    """
    Answer a medical question from the indexed documents, with inline
    [n] citations mapped to source pages.

    A plain `def`: retrieval, reranking and the LLM call are blocking,
    so FastAPI runs this in its threadpool instead of the event loop.
    """
    try:
        return service.answer(body)
    except LLMQuotaExceededError as exc:
        retry = math.ceil(exc.retry_after_seconds) if exc.retry_after_seconds else 60
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The language model's rate limit is exhausted; try again later.",
            headers={"Retry-After": str(retry)},
        ) from exc
    except LLMError as exc:
        logger.error("Generation failed: %s", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "The language model failed to produce an answer.",
        ) from exc
