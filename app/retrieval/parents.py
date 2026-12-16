"""
Parent-child retrieval.

Small chunks embed and rerank precisely, but a 200-token window often
cuts off the sentence before or after that the answer needs. Parent-child
retrieval searches the small chunks and then replaces each hit with the
larger parent passage it was cut from, deduplicating parents shared by
several hits and keeping the rank of the best one.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from uuid import UUID

from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk


class ParentStore:
    """
    In-memory lookup of parent passages by id, filled when an index is
    loaded or built and shared with the search service.
    """

    def __init__(self, parents: Iterable[Chunk] = ()) -> None:
        self._by_id: dict[UUID, Chunk] = {}
        self.replace(parents)

    def replace(self, parents: Iterable[Chunk]) -> None:
        self._by_id = {parent.chunk_id: parent for parent in parents}

    def get(self, parent_id: UUID | None) -> Chunk | None:
        return None if parent_id is None else self._by_id.get(parent_id)

    def __len__(self) -> int:
        return len(self._by_id)


class ParentExpander:
    """
    Maps ranked child chunks to their parents.
    """

    def __init__(self, parents: ParentStore) -> None:
        self._parents = parents

    def expand(
        self,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """
        Up to `top_k` distinct passages in the order of the best-ranked
        child of each. A child without a known parent stands for itself.
        """
        seen: set[UUID] = set()
        expanded: list[RetrievedChunk] = []

        for retrieved in chunks:
            passage = self._parents.get(retrieved.chunk.parent_id) or retrieved.chunk
            if passage.chunk_id in seen:
                continue
            seen.add(passage.chunk_id)
            expanded.append(
                retrieved.model_copy(update={"chunk": passage, "rank": len(expanded) + 1})
            )
            if len(expanded) == top_k:
                break

        return expanded
