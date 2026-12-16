from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.retrieval.sparse.base import BaseSparseRetriever
from app.retrieval.sparse.exceptions import SparseRetrievalError
from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType

CONFIG_FILENAME = "bm25.json"

# Bump when _tokenize changes: an index built with another tokenizer
# would score queries against differently tokenized documents.
TOKENIZER_VERSION = "lower-whitespace-v1"


class BM25Retriever(BaseSparseRetriever):
    """
    Sparse retriever backed by BM25.

    Persistence: saves the BM25 parameters and tokenizer version, and
    rebuilds the term statistics from the stored chunks on load. A
    rebuild is deterministic and takes well under a second at this
    corpus size, and it avoids pickling a third-party object (pickle
    files run code on load and break across library versions).
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        """
        Initialize the BM25 retriever. Defaults match rank_bm25.
        """
        self._k1 = k1
        self._b = b
        self._epsilon = epsilon
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        Tokenize text for BM25.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list[str]
            Lowercased whitespace-separated tokens.
        """
        return text.lower().split()

    def build(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Build the BM25 index.

        Parameters
        ----------
        chunks : Sequence[Chunk]
            Chunks to index.

        Raises
        ------
        SparseRetrievalError
            If indexing fails.
        """
        if not chunks:
            raise SparseRetrievalError(
                "No chunks provided."
            )

        try:
            corpus = [
                self._tokenize(chunk.index_text)
                for chunk in chunks
            ]

            self._bm25 = BM25Okapi(
                corpus,
                k1=self._k1,
                b=self._b,
                epsilon=self._epsilon,
            )
            self._chunks = list(chunks)

        except Exception as exc:
            raise SparseRetrievalError(
                "Failed to build BM25 index."
            ) from exc

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Search the BM25 index.

        Parameters
        ----------
        query : str
            User query.

        top_k : int
            Number of chunks to retrieve.

        Returns
        -------
        list[RetrievedChunk]
            Ranked retrieved chunks.

        Raises
        ------
        SparseRetrievalError
            If searching fails.
        """
        if self._bm25 is None:
            raise SparseRetrievalError(
                "The BM25 index has not been built."
            )

        try:
            query_tokens = self._tokenize(query)

            scores = self._bm25.get_scores(query_tokens)

            ranked_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )[:top_k]

            results: list[RetrievedChunk] = []

            for rank, index in enumerate(
                ranked_indices,
                start=1,
            ):
                results.append(
                    RetrievedChunk(
                        chunk=self._chunks[index],
                        retrieval_score=float(scores[index]),
                        rank=rank,
                        retriever=RetrieverType.BM25,
                    )
                )

            return results

        except Exception as exc:
            raise SparseRetrievalError(
                "Failed to perform sparse retrieval."
            ) from exc

    def _config(self) -> dict[str, object]:
        return {
            "k1": self._k1,
            "b": self._b,
            "epsilon": self._epsilon,
            "tokenizer": TOKENIZER_VERSION,
        }

    def save(
        self,
        directory: Path,
    ) -> None:
        if self._bm25 is None:
            raise SparseRetrievalError("Cannot save an index that was never built.")

        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / CONFIG_FILENAME).write_text(
                json.dumps(self._config(), indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            raise SparseRetrievalError("Failed to save BM25 index.") from exc

    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        path = directory / CONFIG_FILENAME

        if not path.exists():
            raise SparseRetrievalError(f"BM25 config not found: {path}")

        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SparseRetrievalError("Failed to read BM25 config.") from exc

        if config.get("tokenizer") != TOKENIZER_VERSION:
            raise SparseRetrievalError(
                f"BM25 index was built with tokenizer {config.get('tokenizer')!r}, "
                f"this code uses {TOKENIZER_VERSION!r}. Rebuild the index."
            )

        self._k1 = float(config["k1"])
        self._b = float(config["b"])
        self._epsilon = float(config["epsilon"])

        self.build(chunks)
