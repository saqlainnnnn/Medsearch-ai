"""
Single-signal retrievers, used to ablate hybrid retrieval.

Each wraps the same dense or sparse retriever instance the hybrid
retriever uses, so ablations run on the exact same loaded indexes with
no rebuild.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from app.core.timing import timed
from app.retrieval.base import BaseRetriever
from app.retrieval.dense.base import BaseDenseRetriever
from app.retrieval.hybrid.hybrid import DENSE_SUBDIR, SPARSE_SUBDIR
from app.retrieval.sparse.base import BaseSparseRetriever
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType


class DenseOnlyRetriever(BaseRetriever):
    """
    Dense retrieval alone (the query text is ignored).
    """

    def __init__(self, dense_retriever: BaseDenseRetriever) -> None:
        self._dense = dense_retriever

    @property
    def retriever_type(self) -> RetrieverType:
        return RetrieverType.DENSE

    def build(self, embedded_chunks: Sequence[EmbeddedChunk]) -> None:
        self._dense.build(embedded_chunks)

    def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        with timed("dense"):
            return self._dense.search(query_embedding=query_embedding, top_k=top_k)

    def save(self, directory: Path) -> None:
        self._dense.save(directory / DENSE_SUBDIR)

    def load(self, directory: Path, chunks: Sequence[Chunk]) -> None:
        self._dense.load(directory / DENSE_SUBDIR, chunks)


class SparseOnlyRetriever(BaseRetriever):
    """
    BM25 alone (the query embedding is ignored, so not computed).
    """

    uses_query_embedding = False

    def __init__(self, sparse_retriever: BaseSparseRetriever) -> None:
        self._sparse = sparse_retriever

    @property
    def retriever_type(self) -> RetrieverType:
        return RetrieverType.BM25

    def build(self, embedded_chunks: Sequence[EmbeddedChunk]) -> None:
        self._sparse.build([embedded.chunk for embedded in embedded_chunks])

    def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        with timed("bm25"):
            return self._sparse.search(query=query, top_k=top_k)

    def save(self, directory: Path) -> None:
        self._sparse.save(directory / SPARSE_SUBDIR)

    def load(self, directory: Path, chunks: Sequence[Chunk]) -> None:
        self._sparse.load(directory / SPARSE_SUBDIR, chunks)
