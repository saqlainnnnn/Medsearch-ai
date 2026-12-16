from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from app.core.timing import timed
from app.embeddings.base import BaseEmbedder
from app.retrieval.base import BaseRetriever
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievalResult, SearchQuery


class RetrievalPipeline:
    """
    End-to-end retrieval pipeline.

    Responsibilities
    ----------------
    1. Embed the user query.
    2. Run first-stage retrieval (hybrid in production; any
       BaseRetriever can be injected, e.g. for ablations).
    3. Package the results into a RetrievalResult.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        retriever: BaseRetriever,
    ) -> None:
        self._embedder = embedder
        self._retriever = retriever

    @property
    def retriever(self) -> BaseRetriever:
        return self._retriever

    def with_retriever(self, retriever: BaseRetriever) -> RetrievalPipeline:
        """
        A pipeline with the same embedder and a different retriever.
        """
        return RetrievalPipeline(embedder=self._embedder, retriever=retriever)

    def retrieve(
        self,
        query: SearchQuery,
        top_k: int,
    ) -> RetrievalResult:
        """
        Execute the retrieval pipeline.

        Parameters
        ----------
        query : SearchQuery
            User search query.
        top_k : int
            Number of first-stage candidates to return.

        Returns
        -------
        RetrievalResult
            Retrieved chunks and metadata.
        """

        start_time = time.perf_counter()

        if getattr(self._retriever, "uses_query_embedding", True):
            with timed("embed_query"):
                query_embedding = self._embedder.embed_query(
                    query.query,
                )
        else:
            query_embedding = []

        retrieved_chunks = self._retriever.search(
            query=query.query,
            query_embedding=query_embedding,
            top_k=top_k,
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return RetrievalResult(
            query=query,
            retrieved_chunks=retrieved_chunks,
            retriever=self._retriever.retriever_type,
            latency_ms=latency_ms,
        )

    def build(
        self,
        embedded_chunks: list[EmbeddedChunk],
    ) -> None:
        """
        Build all retrieval indexes.
        """

        self._retriever.build(
            embedded_chunks,
        )

    def save(
        self,
        directory: Path,
    ) -> None:
        """
        Save all retrieval indexes.
        """
        self._retriever.save(directory)

    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Load all retrieval indexes.
        """
        self._retriever.load(directory, chunks)
