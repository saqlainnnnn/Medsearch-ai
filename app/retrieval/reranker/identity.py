from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.reranker.base import BaseReranker
from app.schemas.retrieval import RetrievedChunk


class IdentityReranker(BaseReranker):
    """
    Keeps the first-stage order and only truncates to `top_k`.

    Lets the "no rerank" ablations run through the same SearchService
    as production.
    """

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        selected = list(chunks) if top_k is None else list(chunks)[:top_k]
        return [
            chunk.model_copy(update={"rank": rank})
            for rank, chunk in enumerate(selected, start=1)
        ]
