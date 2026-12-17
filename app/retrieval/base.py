from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType


class BaseRetriever(ABC):
    """
    First-stage retriever used by RetrievalPipeline.

    Implementations: HybridRetriever (BM25 + dense + RRF) and the
    single-signal adapters in app.retrieval.single. Since they share one
    interface, the eval harness can swap retrieval strategies through
    dependency injection.
    """


    # False for retrievers that ignore the query embedding (BM25 only):
    # the pipeline then skips embedding the query.
    uses_query_embedding: bool = True

    @property
    @abstractmethod
    def retriever_type(self) -> RetrieverType:
        raise NotImplementedError

    @abstractmethod
    def build(self, embedded_chunks: Sequence[EmbeddedChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        raise NotImplementedError

    @abstractmethod
    def save(self, directory: Path) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, directory: Path, chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError
