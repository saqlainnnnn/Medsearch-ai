from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from app.indexing.exceptions import (
    IndexMismatchError,
    IndexNotFoundError,
    IndexStoreError,
)
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas.document import Chunk
from app.schemas.index import INDEX_SCHEMA_VERSION, ChunkerConfig, IndexManifest

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
CHUNKS_FILENAME = "chunks.jsonl"


class IndexStore:
    """
    Saves and loads the retrieval indexes, chunk metadata and a
    manifest in one directory.

    Layout::

        <directory>/
            manifest.json     # IndexManifest
            chunks.jsonl      # one Chunk per line, in index order
            dense/faiss.index
            sparse/bm25.json

    Chunk metadata is stored once and shared by both retrievers, so
    FAISS row i and BM25 document i are always the same chunk.
    """

    def __init__(
        self,
        directory: str | Path,
    ) -> None:
        self._directory = Path(directory)

    @property
    def directory(self) -> Path:
        return self._directory

    def exists(self) -> bool:
        return (self._directory / MANIFEST_FILENAME).is_file()

    def save(
        self,
        pipeline: RetrievalPipeline,
        chunks: Sequence[Chunk],
        manifest: IndexManifest,
    ) -> None:
        """
        Write a complete index to the store directory.

        Writes into a sibling temporary directory, then swaps it into
        place, so a crash mid-save never leaves a half-written index
        that would later load as valid.
        """
        if manifest.chunk_count != len(chunks):
            raise IndexStoreError(
                f"Manifest says {manifest.chunk_count} chunks but "
                f"{len(chunks)} were given."
            )

        tmp = self._directory.with_name(self._directory.name + ".tmp")
        old = self._directory.with_name(self._directory.name + ".old")

        try:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)

            pipeline.save(tmp)

            with (tmp / CHUNKS_FILENAME).open("w", encoding="utf-8") as fh:
                for chunk in chunks:
                    fh.write(chunk.model_dump_json())
                    fh.write("\n")

            # The manifest goes last: a directory without one is incomplete.
            (tmp / MANIFEST_FILENAME).write_text(
                manifest.model_dump_json(indent=2),
                encoding="utf-8",
            )

            shutil.rmtree(old, ignore_errors=True)
            if self._directory.exists():
                self._directory.rename(old)
            tmp.rename(self._directory)
            shutil.rmtree(old, ignore_errors=True)

        except IndexStoreError:
            raise

        except Exception as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            raise IndexStoreError(
                f"Failed to save index to {self._directory}"
            ) from exc

        logger.info(
            "Saved index: %d chunks from %d documents to %s",
            manifest.chunk_count,
            len(manifest.documents),
            self._directory,
        )

    def read_manifest(self) -> IndexManifest:
        """
        Read and validate the manifest without loading the indexes.
        """
        path = self._directory / MANIFEST_FILENAME

        if not path.is_file():
            raise IndexNotFoundError(f"No index manifest at {path}")

        try:
            return IndexManifest.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except (ValidationError, ValueError) as exc:
            raise IndexStoreError(f"Invalid index manifest: {path}") from exc

    def load(
        self,
        pipeline: RetrievalPipeline,
        embedding_model: str,
        chunker: ChunkerConfig | None = None,
    ) -> IndexManifest:
        """
        Load the persisted indexes into `pipeline`.

        Parameters
        ----------
        pipeline : RetrievalPipeline
            Pipeline whose retrievers receive the loaded indexes.
        embedding_model : str
            The embedding model in use. Must match the one the index was
            built with: query vectors from another model live in a
            different vector space, so search would return confident
            nonsense with no error.
        chunker : ChunkerConfig | None
            The current chunker config. A mismatch only logs a warning:
            the index stays internally consistent, it just doesn't match
            what a rebuild would produce now.

        Raises
        ------
        IndexNotFoundError
            If there is no index at the store directory.
        IndexMismatchError
            If the schema version or embedding model differs.
        """
        manifest = self.read_manifest()

        if manifest.schema_version != INDEX_SCHEMA_VERSION:
            raise IndexMismatchError(
                f"Index schema version {manifest.schema_version} is not "
                f"supported (expected {INDEX_SCHEMA_VERSION}). Rebuild the index."
            )

        if manifest.embedding_model != embedding_model:
            raise IndexMismatchError(
                f"Index was built with embedding model "
                f"{manifest.embedding_model!r} but {embedding_model!r} is "
                f"configured. Rebuild the index or change EMBEDDING_MODEL."
            )

        if chunker is not None and manifest.chunker != chunker:
            logger.warning(
                "Index chunker config %s differs from current config %s; "
                "re-ingest to apply the new chunking.",
                manifest.chunker.model_dump(),
                chunker.model_dump(),
            )

        chunks = self._read_chunks()

        if len(chunks) != manifest.chunk_count:
            raise IndexStoreError(
                f"Manifest lists {manifest.chunk_count} chunks but "
                f"{len(chunks)} were found."
            )

        try:
            pipeline.load(self._directory, chunks)
        except Exception as exc:
            raise IndexStoreError(
                f"Failed to load retrieval indexes from {self._directory}"
            ) from exc

        logger.info(
            "Loaded index: %d chunks from %d documents (built %s)",
            manifest.chunk_count,
            len(manifest.documents),
            manifest.created_at.isoformat(),
        )

        return manifest

    def _read_chunks(self) -> list[Chunk]:
        path = self._directory / CHUNKS_FILENAME

        if not path.is_file():
            raise IndexStoreError(f"Chunk file missing: {path}")

        try:
            with path.open(encoding="utf-8") as fh:
                return [
                    Chunk.model_validate_json(line)
                    for line in fh
                    if line.strip()
                ]
        except (ValidationError, ValueError) as exc:
            raise IndexStoreError(f"Corrupt chunk file: {path}") from exc
