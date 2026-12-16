from pathlib import Path
from unittest.mock import Mock

import pytest

from app.indexing.store import IndexStore
from app.retrieval.parents import ParentStore
from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
    EmbeddedChunk,
    IngestedDocument,
)
from app.schemas.index import ChunkerConfig
from app.services.indexing import IndexingError, IndexingService, scan_sources

CHUNKER = ChunkerConfig(name="SectionAwareChunker", chunk_size=256, chunk_overlap=32)


class FakeIngestion:
    """Makes one chunk per line of the file and one parent per file."""

    def __init__(self) -> None:
        self.ingested: list[list[str]] = []

    def ingest_many(self, paths, sha256s=None):
        self.ingested.append([Path(p).name for p in paths])
        results = []
        for path, digest in zip(paths, sha256s, strict=True):
            path = Path(path)
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            document = Document(
                metadata=DocumentMetadata(title=path.stem, source=path.name),
                content="\n".join(lines) or "x",
            )
            parent = Chunk(document_id=document.document_id, chunk_index=0, content="parent " + path.stem)
            results.append(
                IngestedDocument(
                    document=document,
                    sha256=digest,
                    page_count=1,
                    embedded_chunks=[
                        EmbeddedChunk(
                            chunk=Chunk(
                                document_id=document.document_id,
                                chunk_index=i,
                                content=line,
                                parent_id=parent.chunk_id,
                            ),
                            embedding=[float(len(line)), 1.0],
                        )
                        for i, line in enumerate(lines)
                    ],
                    parents=[parent] if lines else [],
                )
            )
        return results


def make_service(tmp_path: Path, chunker: ChunkerConfig = CHUNKER, model: str = "model-a"):
    ingestion = FakeIngestion()
    pipeline = Mock()
    parents = ParentStore()
    service = IndexingService(
        ingestion=ingestion,
        pipeline=pipeline,
        store=IndexStore(tmp_path / "index"),
        embedding_model=model,
        chunker_config=chunker,
        parents=parents,
    )
    return service, ingestion, pipeline, parents


@pytest.fixture
def source(tmp_path) -> Path:
    src = tmp_path / "raw"
    src.mkdir()
    (src / "a.pdf").write_text("alpha one\nalpha two\n")
    (src / "b.pdf").write_text("beta one\n")
    (src / "notes.txt").write_text("ignored")
    return src


def test_first_update_ingests_everything(tmp_path, source) -> None:
    service, ingestion, pipeline, parents = make_service(tmp_path)

    result = service.update(source)

    assert result.written
    assert result.changes.full_rebuild
    assert sorted(result.changes.added) == ["a.pdf", "b.pdf"]
    assert ingestion.ingested == [["a.pdf", "b.pdf"]]
    assert result.manifest.chunk_count == 3
    assert result.manifest.parent_count == 2
    assert len(pipeline.build.call_args.args[0]) == 3
    assert len(parents) == 2


def test_unchanged_sources_write_no_new_version(tmp_path, source) -> None:
    service, ingestion, _, _ = make_service(tmp_path)
    first = service.update(source)

    second = service.update(source)

    assert not second.written
    assert second.manifest.version == first.manifest.version
    assert len(ingestion.ingested) == 1
    assert len(service.store.list_versions()) == 1


def test_only_changed_and_new_files_are_ingested(tmp_path, source) -> None:
    service, ingestion, _, _ = make_service(tmp_path)
    service.update(source)
    old = {c.content: c.chunk_id for c in service.store.read().chunks}

    (source / "b.pdf").write_text("beta one\nbeta two\n")
    (source / "c.pdf").write_text("gamma\n")
    result = service.update(source)

    assert ingestion.ingested[-1] == ["b.pdf", "c.pdf"]
    assert result.changes.updated == ["b.pdf"]
    assert result.changes.added == ["c.pdf"]
    assert result.changes.unchanged == ["a.pdf"]
    assert not result.changes.full_rebuild

    stored = service.store.read()
    assert stored.manifest.chunk_count == 5
    # Unchanged document keeps its chunks (same ids) and vectors.
    kept = {c.content: c.chunk_id for c in stored.chunks if c.content.startswith("alpha")}
    assert kept == {k: v for k, v in old.items() if k.startswith("alpha")}
    alpha_rows = [i for i, c in enumerate(stored.chunks) if c.content == "alpha one"]
    assert stored.embeddings[alpha_rows[0]].tolist() == [9.0, 1.0]
    assert stored.manifest.previous_version is not None


def test_removed_files_are_dropped(tmp_path, source) -> None:
    service, ingestion, _, parents = make_service(tmp_path)
    service.update(source)

    (source / "b.pdf").unlink()
    result = service.update(source)

    assert result.changes.removed == ["b.pdf"]
    assert ingestion.ingested[-1] == []
    assert [d.source for d in result.manifest.documents] == ["a.pdf"]
    assert result.manifest.chunk_count == 2
    assert len(parents) == 1


def test_identical_files_are_indexed_once(tmp_path, source) -> None:
    (source / "copy-of-a.pdf").write_bytes((source / "a.pdf").read_bytes())
    service, ingestion, _, _ = make_service(tmp_path)

    result = service.update(source)

    assert result.duplicates == {"copy-of-a.pdf": "a.pdf"}
    assert ingestion.ingested == [["a.pdf", "b.pdf"]]


def test_chunker_change_forces_full_rebuild(tmp_path, source) -> None:
    service, _, _, _ = make_service(tmp_path)
    service.update(source)

    other, ingestion, _, _ = make_service(
        tmp_path, chunker=CHUNKER.model_copy(update={"chunk_size": 128})
    )
    result = other.update(source)

    assert result.changes.full_rebuild
    assert ingestion.ingested == [["a.pdf", "b.pdf"]]


def test_full_flag_reingests_everything(tmp_path, source) -> None:
    service, ingestion, _, _ = make_service(tmp_path)
    service.update(source)

    result = service.update(source, full=True)

    assert result.written and result.changes.full_rebuild
    assert ingestion.ingested[-1] == ["a.pdf", "b.pdf"]


def test_load_or_build_loads_existing_index(tmp_path, source) -> None:
    service, _, _, _ = make_service(tmp_path)
    service.update(source)
    fresh, ingestion, pipeline, parents = make_service(tmp_path)

    manifest, built = fresh.load_or_build(source)

    assert built is False
    assert manifest.chunk_count == 3
    assert ingestion.ingested == []
    pipeline.load.assert_called_once()
    assert len(parents) == 2


def test_load_or_build_rebuilds_for_another_embedding_model(tmp_path, source) -> None:
    make_service(tmp_path)[0].update(source)
    other, ingestion, _, _ = make_service(tmp_path, model="model-b")

    _, built = other.load_or_build(source)

    assert built is True
    assert ingestion.ingested == [["a.pdf", "b.pdf"]]


def test_empty_directory_raises(tmp_path) -> None:
    service = make_service(tmp_path)[0]
    (tmp_path / "empty").mkdir()

    with pytest.raises(IndexingError, match="No PDF files"):
        service.update(tmp_path / "empty")


def test_no_extractable_text_raises(tmp_path) -> None:
    src = tmp_path / "raw"
    src.mkdir()
    (src / "blank.pdf").write_text("\n")
    service = make_service(tmp_path)[0]

    with pytest.raises(IndexingError, match="No text"):
        service.update(src)


def test_scan_sources_sorted_and_deduplicated(source) -> None:
    (source / "0-copy.pdf").write_bytes((source / "b.pdf").read_bytes())

    sources, duplicates = scan_sources(source)

    assert list(sources) == ["0-copy.pdf", "a.pdf"]
    assert duplicates == {"b.pdf": "0-copy.pdf"}


def test_renamed_file_is_reused_not_reembedded(tmp_path, source) -> None:
    service, ingestion, _, _ = make_service(tmp_path)
    service.update(source)
    old_ids = {c.chunk_id for c in service.store.read().chunks if c.content.startswith("beta")}

    (source / "b.pdf").rename(source / "b-renamed.pdf")
    result = service.update(source)

    assert result.written
    assert result.changes.renamed == {"b.pdf": "b-renamed.pdf"}
    assert result.changes.removed == []
    assert ingestion.ingested[-1] == []
    stored = service.store.read()
    assert {c.chunk_id for c in stored.chunks if c.content.startswith("beta")} == old_ids
    assert sorted(d.source for d in stored.manifest.documents) == ["a.pdf", "b-renamed.pdf"]
