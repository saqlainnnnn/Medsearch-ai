"""
Keeps the persisted index in step with the source PDFs.

An update compares the source folder with the current index version by
SHA-256 of each file's bytes:

- unchanged files reuse their stored chunks, parents and embeddings;
- new and changed files are parsed, chunked and embedded (in batches);
- files no longer present are dropped;
- byte-identical files under different names are indexed once;
- a renamed file keeps its chunks and vectors (matched by hash).

If nothing changed, no new version is written. Otherwise the retrieval
indexes (FAISS, BM25) are rebuilt from the combined chunks, which is
cheap next to embedding, and saved as a new version.

A change of embedding model or chunker settings forces a full rebuild:
mixing chunks made two different ways in one index would make results
depend on when a file happened to be ingested.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.indexing.exceptions import IndexMismatchError, IndexNotFoundError
from app.indexing.store import IndexStore, StoredIndex
from app.retrieval.parents import ParentStore
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.index import (
    ChunkerConfig,
    IndexChanges,
    IndexedDocument,
    IndexManifest,
)
from app.services.ingestion import IngestionService, sha256_file

logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """
    Raised when an index can be neither loaded nor built.
    """


@dataclass
class _DocEntry:
    record: IndexedDocument
    chunks: list[Chunk]
    embeddings: np.ndarray
    parents: list[Chunk]


@dataclass
class UpdateResult:
    manifest: IndexManifest
    changes: IndexChanges
    written: bool  # False when the index was already up to date
    duplicates: dict[str, str] = field(default_factory=dict)  # skipped file -> kept file


def scan_sources(source_dir: Path) -> tuple[dict[str, tuple[Path, str]], dict[str, str]]:
    """
    PDFs in `source_dir` by file name, with their SHA-256, and the
    duplicates left out (file name -> name of the identical file kept).
    The first name in sorted order wins.
    """
    sources: dict[str, tuple[Path, str]] = {}
    by_hash: dict[str, str] = {}
    duplicates: dict[str, str] = {}
    for path in sorted(source_dir.glob("*.pdf")):
        digest = sha256_file(path)
        if digest in by_hash:
            duplicates[path.name] = by_hash[digest]
            logger.warning("Skipping %s: identical to %s", path.name, by_hash[digest])
            continue
        by_hash[digest] = path.name
        sources[path.name] = (path, digest)
    return sources, duplicates


class IndexingService:
    """
    Makes the retrieval pipeline ready to search: loads the current
    index version if it is usable, and builds or updates it otherwise.
    """

    def __init__(
        self,
        ingestion: IngestionService,
        pipeline: RetrievalPipeline,
        store: IndexStore,
        embedding_model: str,
        chunker_config: ChunkerConfig,
        parents: ParentStore | None = None,
    ) -> None:
        self._ingestion = ingestion
        self._pipeline = pipeline
        self._store = store
        self._embedding_model = embedding_model
        self._chunker_config = chunker_config
        self._parents = parents if parents is not None else ParentStore()

    @property
    def store(self) -> IndexStore:
        return self._store

    @property
    def parents(self) -> ParentStore:
        return self._parents

    def load(self, version: str | None = None) -> IndexManifest:
        stored = self._store.load(
            self._pipeline,
            embedding_model=self._embedding_model,
            chunker=self._chunker_config,
            version=version,
        )
        self._parents.replace(stored.parents)
        return stored.manifest

    def load_or_build(
        self,
        source_dir: Path,
        rebuild: bool = False,
    ) -> tuple[IndexManifest, bool]:
        """
        Returns
        -------
        (manifest, built)
            `built` is True when a new version was written.
        """
        if not rebuild:
            try:
                return self.load(), False
            except IndexNotFoundError:
                logger.info("No index at %s; building one.", self._store.directory)
            except IndexMismatchError as exc:
                # The index is a derived artifact, so rebuilding it is
                # always safe; using an incompatible one is not.
                logger.warning("Rebuilding incompatible index: %s", exc)

        result = self.update(source_dir, full=True)
        return result.manifest, True

    def build(self, source_dir: Path) -> IndexManifest:
        """
        Ingest every PDF in `source_dir` from scratch and save a version.
        """
        return self.update(source_dir, full=True).manifest

    # -----------------------------------------------------------------

    def _previous(self, full: bool) -> StoredIndex | None:
        """
        The current version, if an incremental update can build on it.
        """
        if full:
            return None
        try:
            stored = self._store.read()
            self._store.check_compatible(
                stored.manifest,
                self._embedding_model,
                self._chunker_config,
                strict_chunker=True,
            )
            return stored
        except IndexNotFoundError:
            return None
        except IndexMismatchError as exc:
            logger.warning("Full rebuild: %s", exc)
            return None

    @staticmethod
    def _entries(stored: StoredIndex) -> dict[str, _DocEntry]:
        rows: dict = {}
        for i, chunk in enumerate(stored.chunks):
            rows.setdefault(chunk.document_id, []).append(i)
        parents: dict = {}
        for parent in stored.parents:
            parents.setdefault(parent.document_id, []).append(parent)

        entries = {}
        for record in stored.manifest.documents:
            idx = rows.get(record.document_id, [])
            entries[record.source] = _DocEntry(
                record=record,
                chunks=[stored.chunks[i] for i in idx],
                embeddings=stored.embeddings[idx],
                parents=parents.get(record.document_id, []),
            )
        return entries

    def update(self, source_dir: Path, full: bool = False) -> UpdateResult:
        """
        Bring the index in line with the PDFs in `source_dir`, re-embedding
        only new and changed files (all files when `full`).
        """
        sources, duplicates = scan_sources(source_dir)
        if not sources:
            raise IndexingError(f"No PDF files found in {source_dir.resolve()}")

        previous = self._previous(full)
        old = self._entries(previous) if previous else {}

        changes = IndexChanges(full_rebuild=previous is None)
        keep: dict[str, _DocEntry] = {}
        to_ingest: list[tuple[str, Path, str]] = []

        by_hash = {entry.record.sha256: entry for entry in old.values()}

        for name, (path, digest) in sources.items():
            entry = old.get(name)
            if entry is not None and entry.record.sha256 == digest:
                keep[name] = entry
                changes.unchanged.append(name)
            elif digest in by_hash:
                # Same bytes indexed under another name (renamed or copied
                # file): reuse its chunks and vectors under the new name.
                moved = by_hash[digest]
                keep[name] = _DocEntry(
                    record=moved.record.model_copy(update={"source": name}),
                    chunks=moved.chunks,
                    embeddings=moved.embeddings,
                    parents=moved.parents,
                )
                changes.renamed[moved.record.source] = name
            else:
                to_ingest.append((name, path, digest))
                (changes.updated if entry is not None else changes.added).append(name)
        changes.removed = sorted(set(old) - set(sources) - set(changes.renamed))

        if previous is not None and not to_ingest and not changes.removed and not changes.renamed:
            logger.info("Index %s is up to date.", previous.manifest.version)
            return UpdateResult(previous.manifest, changes, written=False, duplicates=duplicates)

        ingested = self._ingestion.ingest_many(
            [path for _, path, _ in to_ingest],
            sha256s=[digest for _, _, digest in to_ingest],
        )
        for (name, _, _), item in zip(to_ingest, ingested, strict=True):
            keep[name] = _DocEntry(
                record=IndexedDocument(
                    document_id=item.document.document_id,
                    source=name,
                    title=item.document.metadata.title,
                    sha256=item.sha256,
                    page_count=item.page_count,
                    chunk_count=len(item.embedded_chunks),
                    parent_count=len(item.parents),
                ),
                chunks=[e.chunk for e in item.embedded_chunks],
                embeddings=(
                    np.asarray([e.embedding for e in item.embedded_chunks], dtype=np.float32)
                    if item.embedded_chunks
                    else np.zeros((0, 0), dtype=np.float32)
                ),
                parents=item.parents,
            )

        ordered = [keep[name] for name in sorted(keep)]
        chunks = [c for e in ordered for c in e.chunks]
        if not chunks:
            raise IndexingError(f"No text could be extracted from the PDFs in {source_dir}")
        embeddings = np.vstack([e.embeddings for e in ordered if len(e.chunks)])
        parents = [p for e in ordered for p in e.parents]

        self._pipeline.build(
            [
                EmbeddedChunk(chunk=chunk, embedding=vector.tolist())
                for chunk, vector in zip(chunks, embeddings, strict=True)
            ]
        )

        manifest = IndexManifest(
            embedding_model=self._embedding_model,
            embedding_dimension=int(embeddings.shape[1]),
            chunker=self._chunker_config,
            documents=[e.record for e in ordered],
            chunk_count=len(chunks),
            parent_count=len(parents),
            changes=changes,
        )
        manifest = self._store.save(self._pipeline, chunks, embeddings, manifest, parents)
        self._parents.replace(parents)

        logger.info(
            "Index %s: %d added, %d updated, %d removed, %d unchanged",
            manifest.version,
            len(changes.added),
            len(changes.updated),
            len(changes.removed),
            len(changes.unchanged),
        )
        return UpdateResult(manifest, changes, written=True, duplicates=duplicates)
