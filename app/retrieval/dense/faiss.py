from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np

from app.retrieval.dense.base import BaseDenseRetriever
from app.retrieval.dense.exceptions import DenseRetrievalError
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType

INDEX_FILENAME = "faiss.index"


class FAISSDenseRetriever(BaseDenseRetriever):
    """
    Dense retriever backed by a FAISS index.
    """

    def __init__(
        self,
        normalize: bool = True,
    ) -> None:
        """
        Initialize the dense retriever.

        Parameters
        ----------
        normalize : bool
            Whether to L2-normalize embeddings before indexing
            and querying.
        """
        self._normalize = normalize
        self._index: faiss.Index | None = None
        # Only the chunks are kept: the vectors live in the FAISS index.
        self._chunks: list[Chunk] = []

    def _create_index(
        self,
        dimension: int,
    ) -> faiss.Index:
        """
        Create a FAISS index.

        Exact inner-product search. On normalized vectors this is cosine
        similarity. At a few thousand chunks, brute force takes about a
        millisecond, so an approximate index isn't needed.
        """
        return faiss.IndexFlatIP(dimension)

    def build(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """
        Build the FAISS index.

        Parameters
        ----------
        embedded_chunks : Sequence[EmbeddedChunk]
            Embedded chunks to index.

        Raises
        ------
        DenseRetrievalError
            If indexing fails.
        """
        if not embedded_chunks:
            raise DenseRetrievalError(
                "No embedded chunks provided."
            )

        try:
            vectors = np.asarray(
                [chunk.embedding for chunk in embedded_chunks],
                dtype=np.float32,
            )

            if self._normalize:
                faiss.normalize_L2(vectors)

            self._index = self._create_index(
                vectors.shape[1],
            )

            self._index.add(vectors)

            self._chunks = [
                embedded.chunk for embedded in embedded_chunks
            ]

        except Exception as exc:
            raise DenseRetrievalError(
                "Failed to build FAISS index."
            ) from exc

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Search the FAISS index.

        Parameters
        ----------
        query_embedding : Sequence[float]
            Embedded query.

        top_k : int
            Number of results to retrieve.

        Returns
        -------
        list[RetrievedChunk]
            Retrieved chunks ordered by similarity.

        Raises
        ------
        DenseRetrievalError
            If search fails.
        """
        if self._index is None:
            raise DenseRetrievalError(
                "The FAISS index has not been built."
            )

        try:
            query = np.asarray(
                [query_embedding],
                dtype=np.float32,
            )

            if self._normalize:
                faiss.normalize_L2(query)

            scores, indices = self._index.search(
                query,
                top_k,
            )

            results: list[RetrievedChunk] = []

            for score, index in zip(scores[0], indices[0], strict=True):
                if index == -1:
                    continue

                results.append(
                    RetrievedChunk(
                        chunk=self._chunks[index],
                        retrieval_score=float(score),
                        rank=len(results) + 1,
                        retriever=RetrieverType.DENSE,
                    )
                )

            return results

        except Exception as exc:
            raise DenseRetrievalError(
                "Failed to perform dense retrieval."
            ) from exc

    def save(
        self,
        directory: Path,
    ) -> None:
        if self._index is None:
            raise DenseRetrievalError("Cannot save an index that was never built.")

        try:
            directory.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(directory / INDEX_FILENAME))
        except Exception as exc:
            raise DenseRetrievalError("Failed to save FAISS index.") from exc

    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        path = directory / INDEX_FILENAME

        if not path.exists():
            raise DenseRetrievalError(f"FAISS index not found: {path}")

        try:
            index = faiss.read_index(str(path))
        except Exception as exc:
            raise DenseRetrievalError("Failed to load FAISS index.") from exc

        if index.ntotal != len(chunks):
            raise DenseRetrievalError(
                f"FAISS index holds {index.ntotal} vectors but "
                f"{len(chunks)} chunks were provided."
            )

        self._index = index
        self._chunks = list(chunks)
