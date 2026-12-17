from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from app.core.timing import timed
from app.retrieval.base import BaseRetriever
from app.retrieval.dense.base import BaseDenseRetriever
from app.retrieval.hybrid.rrf import ReciprocalRankFusion
from app.retrieval.sparse.base import BaseSparseRetriever
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType

DENSE_SUBDIR = "dense"
SPARSE_SUBDIR = "sparse"


class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever that combines dense and sparse retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        dense_retriever: BaseDenseRetriever,
        sparse_retriever: BaseSparseRetriever,
        rrf: ReciprocalRankFusion | None = None,
    ) -> None:
        """
        Initialize the hybrid retriever.

        Parameters
        ----------
        dense_retriever : BaseDenseRetriever
            Dense retrieval implementation.

        sparse_retriever : BaseSparseRetriever
            Sparse retrieval implementation.

        rrf : ReciprocalRankFusion | None
            Fusion algorithm. If None, a default RRF instance is used.
        """
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._rrf = rrf or ReciprocalRankFusion()

    @property
    def retriever_type(self) -> RetrieverType:
        return RetrieverType.HYBRID

    @property
    def dense(self) -> BaseDenseRetriever:
        return self._dense

    @property
    def sparse(self) -> BaseSparseRetriever:
        return self._sparse

    def build(
        self,
        embedded_chunks: list[EmbeddedChunk],
    ) -> None:
        """
        Build both dense and sparse retrieval indexes.

        Parameters
        ----------
        embedded_chunks : list[EmbeddedChunk]
            Embedded document chunks.
        """

        self._dense.build(
            embedded_chunks,
        )

        self._sparse.build(
            [chunk.chunk for chunk in embedded_chunks],
        )

    def save(
        self,
        directory: Path,
    ) -> None:
        """
        Save both indexes to subdirectories of `directory`.
        """
        self._dense.save(directory / DENSE_SUBDIR)
        self._sparse.save(directory / SPARSE_SUBDIR)

    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Load both indexes from `directory`.
        """
        self._dense.load(directory / DENSE_SUBDIR, chunks)
        self._sparse.load(directory / SPARSE_SUBDIR, chunks)

    def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """
        Perform hybrid retrieval.

        Parameters
        ----------
        query : str
            User query.

        query_embedding : list[float]
            Dense embedding of the query.

        top_k : int
            Number of results to return.

        Returns
        -------
        list[RetrievedChunk]
            Fused retrieval results.
        """

        with timed("dense"):
            dense_results = self._dense.search(
                query_embedding=query_embedding,
                top_k=top_k,
            )

        with timed("bm25"):
            sparse_results = self._sparse.search(
                query=query,
                top_k=top_k,
            )

        with timed("rrf"):
            return self._rrf.fuse(
                rankings=[
                    dense_results,
                    sparse_results,
                ],
                top_k=top_k,
            )
