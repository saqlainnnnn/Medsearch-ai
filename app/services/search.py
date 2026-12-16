from __future__ import annotations

from app.config.settings import settings
from app.core.timing import timed
from app.retrieval.parents import ParentExpander
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.reranker.base import BaseReranker
from app.schemas.retrieval import RetrievalResult, SearchQuery


class SearchService:
    """
    High-level search service.

    Two-stage search: cheap hybrid retrieval gathers `candidate_k`
    candidates (high recall), then the cross-encoder reranks them and
    keeps `final_k` (high precision). With candidate_k == final_k the
    reranker can only reorder and never change which chunks reach the
    LLM, so the constructor rejects candidate_k < final_k.
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        reranker: BaseReranker,
        candidate_k: int | None = None,
        final_k: int | None = None,
        expander: ParentExpander | None = None,
    ) -> None:
        """
        Parameters
        ----------
        candidate_k : int | None
            First-stage candidates. Defaults to settings.top_k.
        final_k : int | None
            Chunks kept after reranking. Defaults to settings.final_top_k.
            A query can lower or raise it with SearchQuery.top_k.
        expander : ParentExpander | None
            For parent-child retrieval: all candidates are reranked, then
            mapped to up to `final_k` distinct parent passages.
        """
        self._retrieval_pipeline = retrieval_pipeline
        self._reranker = reranker
        self._candidate_k = candidate_k or settings.top_k
        self._final_k = final_k or settings.final_top_k
        self._expander = expander

        if self._final_k > self._candidate_k:
            raise ValueError(
                f"final_k ({self._final_k}) must be <= candidate_k "
                f"({self._candidate_k})."
            )

    def search(
        self,
        query: SearchQuery,
    ) -> RetrievalResult:
        """
        Execute the complete search pipeline.

        Parameters
        ----------
        query : SearchQuery
            User search query.

        Returns
        -------
        RetrievalResult
            Reranked retrieval results.
        """

        final_k = query.top_k or self._final_k

        # A query asking for more chunks than the default candidate pool
        # widens the pool, so reranking still has candidates to choose from.
        candidate_k = max(self._candidate_k, final_k)

        retrieval_result = self._retrieval_pipeline.retrieve(
            query,
            top_k=candidate_k,
        )

        with timed("rerank"):
            reranked_chunks = self._reranker.rerank(
                query=query.query,
                chunks=retrieval_result.retrieved_chunks,
                # With parents, keep the full ranking: several top children
                # can share one parent, so final_k children may yield
                # fewer than final_k passages.
                top_k=None if self._expander else final_k,
            )

        if self._expander is not None:
            reranked_chunks = self._expander.expand(reranked_chunks, final_k)

        return retrieval_result.model_copy(
            update={
                "retrieved_chunks": reranked_chunks,
            }
        )
