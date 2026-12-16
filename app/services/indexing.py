from __future__ import annotations

import logging
from pathlib import Path

from app.indexing.exceptions import IndexMismatchError, IndexNotFoundError
from app.indexing.store import IndexStore
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas.index import ChunkerConfig, IndexManifest
from app.services.ingestion import IngestionService

logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """
    Raised when an index can be neither loaded nor built.
    """


class IndexingService:
    """
    Makes the retrieval pipeline ready to search: loads the persisted
    index if it is usable, otherwise ingests the corpus and saves a new
    one.
    """

    def __init__(
        self,
        ingestion: IngestionService,
        pipeline: RetrievalPipeline,
        store: IndexStore,
        embedding_model: str,
        chunker_config: ChunkerConfig,
    ) -> None:
        self._ingestion = ingestion
        self._pipeline = pipeline
        self._store = store
        self._embedding_model = embedding_model
        self._chunker_config = chunker_config

    def load_or_build(
        self,
        source_dir: Path,
        rebuild: bool = False,
    ) -> tuple[IndexManifest, bool]:
        """
        Returns
        -------
        (manifest, built)
            `built` is True when the index was rebuilt, False when loaded.
        """
        if not rebuild:
            try:
                manifest = self._store.load(
                    self._pipeline,
                    embedding_model=self._embedding_model,
                    chunker=self._chunker_config,
                )
                return manifest, False

            except IndexNotFoundError:
                logger.info("No index at %s; building one.", self._store.directory)

            except IndexMismatchError as exc:
                # The index is a derived artifact, so rebuilding it is
                # always safe; using an incompatible one is not.
                logger.warning("Rebuilding incompatible index: %s", exc)

        return self.build(source_dir), True

    def build(
        self,
        source_dir: Path,
    ) -> IndexManifest:
        """
        Ingest every PDF in `source_dir`, build the indexes and save them.
        """
        pdf_paths = sorted(source_dir.glob("*.pdf"))

        if not pdf_paths:
            raise IndexingError(f"No PDF files found in {source_dir.resolve()}")

        ingested = [self._ingestion.ingest(path) for path in pdf_paths]

        embedded_chunks = [
            embedded
            for item in ingested
            for embedded in item.embedded_chunks
        ]

        if not embedded_chunks:
            raise IndexingError(
                f"No text could be extracted from the PDFs in {source_dir}"
            )

        self._pipeline.build(embedded_chunks)

        manifest = self._ingestion.build_manifest(ingested)

        self._store.save(
            self._pipeline,
            [embedded.chunk for embedded in embedded_chunks],
            manifest,
        )

        return manifest
