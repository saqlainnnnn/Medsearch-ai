from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status

from app.schemas.index import IndexedDocument
from app.services.documents import DocumentNotFoundError, DocumentService

router = APIRouter(tags=["Documents"])


def _documents(request: Request) -> DocumentService:
    service = getattr(request.app.state, "document_service", None)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No index loaded.")
    return service


@router.get("/documents", response_model=list[IndexedDocument])
def list_documents(request: Request) -> list[IndexedDocument]:
    """The documents in the live index."""
    return _documents(request).documents()


@router.get(
    "/documents/{document_id}/pages/{page_number}.png",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def page_image(
    request: Request,
    document_id: UUID,
    page_number: int,
    highlight: str | None = Query(default=None, max_length=4000, description="Text to highlight on the page."),
) -> Response:
    """A source page rendered as PNG, with a passage highlighted."""
    try:
        png = _documents(request).render_page(document_id, page_number, highlight)
    except DocumentNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@router.get("/eval/summary", tags=["Evaluation"])
def eval_summary(request: Request) -> dict:
    """
    The latest evaluation summary (eval/results/.../summary.json), for
    the demo's results view. 404 when the image ships without eval data.
    """
    path = Path(getattr(request.app.state, "eval_summary_path", "") or "")
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No evaluation summary available.")
    return json.loads(path.read_text(encoding="utf-8"))
