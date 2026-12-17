"""
Versioned on-disk storage for the retrieval index.

Layout::

    <root>/
        CURRENT                      # name of the active version
        versions/
            <version>/
                manifest.json        # IndexManifest
                chunks.jsonl         # one Chunk per line, in index order
                embeddings.npy       # float32, row i = chunk i
                parents.jsonl        # parent passages (may be empty)
                dense/faiss.index
                sparse/bm25.json

Every save writes a new version directory and then switches CURRENT to
it, so a running index is never modified in place: a crash mid-save
leaves the previous version current, and a bad build can be rolled back
by pointing CURRENT at an older version. The newest `keep_versions`
versions are kept.

Embeddings are stored next to the chunks so an incremental update can
reuse the vectors of unchanged documents instead of re-encoding them.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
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

CURRENT_FILENAME = "CURRENT"
VERSIONS_DIRNAME = "versions"
MANIFEST_FILENAME = "manifest.json"
CHUNKS_FILENAME = "chunks.jsonl"
PARENTS_FILENAME = "parents.jsonl"
EMBEDDINGS_FILENAME = "embeddings.npy"

_VERSION_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class IndexVersion:
    name: str
    manifest: IndexManifest | None  # None if the manifest is unreadable
    is_current: bool


@dataclass(frozen=True)
class StoredIndex:
    """
    Everything in one index version, without the retriever structures.
    """

    manifest: IndexManifest
    chunks: list[Chunk]
    parents: list[Chunk]
    embeddings: np.ndarray


def _write_jsonl(path: Path, chunks: Sequence[Chunk]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json())
            fh.write("\n")


def _read_jsonl(path: Path) -> list[Chunk]:
    if not path.is_file():
        raise IndexStoreError(f"File missing: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            return [Chunk.model_validate_json(line) for line in fh if line.strip()]
    except (ValidationError, ValueError) as exc:
        raise IndexStoreError(f"Corrupt chunk file: {path}") from exc


class IndexStore:
    """
    Saves, loads, lists and rolls back index versions under one root.
    """

    def __init__(
        self,
        directory: str | Path,
        keep_versions: int = 5,
    ) -> None:
        if keep_versions < 1:
            raise ValueError("keep_versions must be >= 1.")
        self._root = Path(directory)
        self._keep = keep_versions

    @property
    def directory(self) -> Path:
        return self._root

    @property
    def versions_dir(self) -> Path:
        return self._root / VERSIONS_DIRNAME

    def version_dir(self, name: str) -> Path:
        if not _VERSION_NAME.match(name):
            raise IndexStoreError(f"Invalid version name: {name!r}")
        return self.versions_dir / name

    # -----------------------------------------------------------------
    # CURRENT pointer
    # -----------------------------------------------------------------

    def current_version(self) -> str | None:
        path = self._root / CURRENT_FILENAME
        if not path.is_file():
            return None
        name = path.read_text(encoding="utf-8").strip()
        return name or None

    def set_current(self, name: str) -> None:
        """
        Point CURRENT at an existing, complete version (atomic replace).
        """
        if not (self.version_dir(name) / MANIFEST_FILENAME).is_file():
            raise IndexNotFoundError(f"No complete index version {name!r}")
        tmp = self._root / f"{CURRENT_FILENAME}.tmp"
        tmp.write_text(name + "\n", encoding="utf-8")
        os.replace(tmp, self._root / CURRENT_FILENAME)

    def exists(self) -> bool:
        name = self.current_version()
        return name is not None and (self.version_dir(name) / MANIFEST_FILENAME).is_file()

    # -----------------------------------------------------------------
    # Listing and rollback
    # -----------------------------------------------------------------

    def list_versions(self) -> list[IndexVersion]:
        """
        Complete versions, oldest first.
        """
        if not self.versions_dir.is_dir():
            return []
        current = self.current_version()
        versions = []
        for path in self.versions_dir.iterdir():
            if not path.is_dir() or path.name.endswith(".tmp"):
                continue
            if not (path / MANIFEST_FILENAME).is_file():
                continue
            try:
                manifest = self.read_manifest(path.name)
            except IndexStoreError:
                manifest = None
            versions.append(IndexVersion(path.name, manifest, path.name == current))

        def sort_key(v: IndexVersion) -> tuple[datetime, str]:
            created = v.manifest.created_at if v.manifest else datetime.min.replace(tzinfo=UTC)
            return created, v.name

        return sorted(versions, key=sort_key)

    def rollback(self, to: str | None = None) -> str:
        """
        Make an older version current: `to`, or the version created just
        before the current one. Returns the new current version.
        """
        if to is not None:
            self.set_current(to)
            return to

        versions = [v.name for v in self.list_versions()]
        current = self.current_version()
        if current not in versions:
            raise IndexNotFoundError("No current index version to roll back from.")
        position = versions.index(current)
        if position == 0:
            raise IndexNotFoundError(f"{current} is the oldest version kept; nothing to roll back to.")
        target = versions[position - 1]
        self.set_current(target)
        return target

    def prune(self) -> list[str]:
        """
        Delete all but the newest `keep_versions` versions (never the
        current one) and leftover temporary directories.
        """
        removed = []
        if self.versions_dir.is_dir():
            for path in self.versions_dir.glob("*.tmp"):
                shutil.rmtree(path, ignore_errors=True)
        versions = self.list_versions()
        current = self.current_version()
        for version in versions[: max(0, len(versions) - self._keep)]:
            if version.name == current:
                continue
            shutil.rmtree(self.version_dir(version.name), ignore_errors=True)
            removed.append(version.name)
        return removed

    # -----------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------

    def save(
        self,
        pipeline: RetrievalPipeline,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        manifest: IndexManifest,
        parents: Sequence[Chunk] = (),
    ) -> IndexManifest:
        """
        Write a new version and make it current. Returns the manifest as
        stored (with `version` and `previous_version` filled in).
        """
        if manifest.chunk_count != len(chunks):
            raise IndexStoreError(
                f"Manifest says {manifest.chunk_count} chunks but {len(chunks)} were given."
            )
        if embeddings.shape[0] != len(chunks):
            raise IndexStoreError(
                f"{embeddings.shape[0]} embeddings for {len(chunks)} chunks."
            )

        name = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
        manifest = manifest.model_copy(
            update={"version": name, "previous_version": self.current_version()}
        )
        final = self.version_dir(name)
        tmp = final.with_name(name + ".tmp")

        try:
            tmp.mkdir(parents=True)
            pipeline.save(tmp)
            _write_jsonl(tmp / CHUNKS_FILENAME, chunks)
            _write_jsonl(tmp / PARENTS_FILENAME, parents)
            np.save(tmp / EMBEDDINGS_FILENAME, embeddings.astype(np.float32))
            # The manifest goes last: a directory without one is incomplete.
            (tmp / MANIFEST_FILENAME).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            tmp.rename(final)
            self.set_current(name)
        except IndexStoreError:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            raise IndexStoreError(f"Failed to save index version {name}") from exc

        pruned = self.prune()
        logger.info(
            "Saved index version %s: %d chunks, %d parents, %d documents%s",
            name,
            manifest.chunk_count,
            len(parents),
            len(manifest.documents),
            f" (pruned {len(pruned)} old versions)" if pruned else "",
        )
        return manifest

    # -----------------------------------------------------------------
    # Read and load
    # -----------------------------------------------------------------

    def _resolve(self, version: str | None) -> str:
        name = version or self.current_version()
        if name is None:
            if (self._root / MANIFEST_FILENAME).is_file():
                raise IndexNotFoundError(
                    f"{self._root} holds an index in the old unversioned layout; rebuild it."
                )
            raise IndexNotFoundError(f"No index at {self._root}")
        return name

    def read_manifest(self, version: str | None = None) -> IndexManifest:
        """
        Read and validate a version's manifest (default: current).
        """
        path = self.version_dir(self._resolve(version)) / MANIFEST_FILENAME
        if not path.is_file():
            raise IndexNotFoundError(f"No index manifest at {path}")
        try:
            return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, ValueError) as exc:
            raise IndexStoreError(f"Invalid index manifest: {path}") from exc

    def check_compatible(
        self,
        manifest: IndexManifest,
        embedding_model: str,
        chunker: ChunkerConfig | None,
        strict_chunker: bool = False,
    ) -> None:
        """
        Raises IndexMismatchError if `manifest` can't be used with the
        running configuration.

        A different embedding model is always fatal: query vectors would
        live in another vector space and search would return confident
        nonsense with no error. A different chunker only warns on load
        (the index is still internally consistent), but is fatal when
        `strict_chunker` is set, as for incremental updates, which must
        not mix chunks made two different ways.
        """
        if manifest.schema_version != INDEX_SCHEMA_VERSION:
            raise IndexMismatchError(
                f"Index schema version {manifest.schema_version} is not supported "
                f"(expected {INDEX_SCHEMA_VERSION}). Rebuild the index."
            )
        if manifest.embedding_model != embedding_model:
            raise IndexMismatchError(
                f"Index was built with embedding model {manifest.embedding_model!r} but "
                f"{embedding_model!r} is configured. Rebuild the index or change EMBEDDING_MODEL."
            )
        if chunker is not None and manifest.chunker != chunker:
            message = (
                f"Index chunker config {manifest.chunker.model_dump()} differs from "
                f"current config {chunker.model_dump()}"
            )
            if strict_chunker:
                raise IndexMismatchError(message)
            logger.warning("%s; re-ingest to apply the new chunking.", message)

    def read(self, version: str | None = None) -> StoredIndex:
        """
        Manifest, chunks, parents and embeddings of a version.
        """
        name = self._resolve(version)
        directory = self.version_dir(name)
        manifest = self.read_manifest(name)
        chunks = _read_jsonl(directory / CHUNKS_FILENAME)
        parents = _read_jsonl(directory / PARENTS_FILENAME)
        try:
            embeddings = np.load(directory / EMBEDDINGS_FILENAME)
        except (OSError, ValueError) as exc:
            raise IndexStoreError(f"Cannot read embeddings in {directory}") from exc

        if len(chunks) != manifest.chunk_count or embeddings.shape[0] != len(chunks):
            raise IndexStoreError(
                f"Index {name} is inconsistent: manifest {manifest.chunk_count} chunks, "
                f"{len(chunks)} in chunks.jsonl, {embeddings.shape[0]} embeddings."
            )
        return StoredIndex(manifest, chunks, parents, embeddings)

    def load(
        self,
        pipeline: RetrievalPipeline,
        embedding_model: str,
        chunker: ChunkerConfig | None = None,
        version: str | None = None,
    ) -> StoredIndex:
        """
        Load a version (default: current) into `pipeline`.

        Raises
        ------
        IndexNotFoundError
            If there is no such index.
        IndexMismatchError
            If the schema version or embedding model differs.
        """
        name = self._resolve(version)
        stored = self.read(name)
        self.check_compatible(stored.manifest, embedding_model, chunker)

        try:
            pipeline.load(self.version_dir(name), stored.chunks)
        except Exception as exc:
            raise IndexStoreError(f"Failed to load retrieval indexes of version {name}") from exc

        logger.info(
            "Loaded index version %s: %d chunks from %d documents",
            name,
            stored.manifest.chunk_count,
            len(stored.manifest.documents),
        )
        return stored
