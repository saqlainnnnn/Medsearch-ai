import json
from unittest.mock import Mock

import numpy as np
import pytest

from app.indexing.exceptions import IndexMismatchError, IndexNotFoundError, IndexStoreError
from app.indexing.store import IndexStore
from app.retrieval.dense.faiss import FAISSDenseRetriever
from app.retrieval.hybrid.hybrid import HybridRetriever
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.sparse.bm25 import BM25Retriever
from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.index import ChunkerConfig, IndexedDocument, IndexManifest
from app.schemas.retrieval import SearchQuery

DOC_ID = "00000000-0000-0000-0000-000000000001"
MODEL = "BAAI/bge-small-en-v1.5"
TEXTS = [
    "Metformin is the first-line therapy for type 2 diabetes.",
    "Insulin regulates blood glucose levels.",
    "Obesity increases cardiovascular risk.",
]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
CHUNKER = ChunkerConfig(name="RecursiveChunker", chunk_size=256, chunk_overlap=32, tokenizer="tok")


def make_embedded(n: int = 3) -> list[EmbeddedChunk]:
    return [
        EmbeddedChunk(
            chunk=Chunk(
                document_id=DOC_ID,
                chunk_index=i,
                content=text,
                source_title="Guide",
                page_number=i + 1,
                page_end=i + 1,
                token_count=len(text.split()),
            ),
            embedding=vector,
        )
        for i, (text, vector) in enumerate(zip(TEXTS[:n], VECTORS[:n], strict=True))
    ]


def make_pipeline(query_vector=(0.0, 1.0, 0.0)) -> RetrievalPipeline:
    embedder = Mock()
    embedder.embed_query.return_value = list(query_vector)
    return RetrievalPipeline(
        embedder=embedder,
        retriever=HybridRetriever(
            dense_retriever=FAISSDenseRetriever(),
            sparse_retriever=BM25Retriever(),
        ),
    )


def make_manifest(model: str = MODEL, count: int = 3) -> IndexManifest:
    return IndexManifest(
        embedding_model=model,
        embedding_dimension=3,
        chunker=CHUNKER,
        documents=[
            IndexedDocument(
                document_id=DOC_ID, source="guide.pdf", title="Guide",
                sha256="a" * 64, page_count=3, chunk_count=count,
            )
        ],
        chunk_count=count,
    )


def save(store: IndexStore, n: int = 3, parents: list[Chunk] | None = None) -> IndexManifest:
    embedded = make_embedded(n)
    pipeline = make_pipeline()
    pipeline.build(embedded)
    return store.save(
        pipeline,
        [e.chunk for e in embedded],
        np.asarray([e.embedding for e in embedded], dtype=np.float32),
        make_manifest(count=n),
        parents or [],
    )


@pytest.fixture
def store(tmp_path) -> IndexStore:
    store = IndexStore(tmp_path / "index")
    save(store)
    return store


def current_dir(store: IndexStore):
    return store.version_dir(store.current_version())


# -----------------------------
# Save / load
# -----------------------------


def test_save_writes_versioned_layout(store: IndexStore) -> None:
    directory = current_dir(store)

    for name in ("manifest.json", "chunks.jsonl", "parents.jsonl", "embeddings.npy"):
        assert (directory / name).is_file()
    assert (directory / "dense" / "faiss.index").is_file()
    assert (directory / "sparse" / "bm25.json").is_file()
    assert (store.directory / "CURRENT").read_text().strip() == directory.name
    assert store.exists()
    assert store.read_manifest().version == directory.name


def test_load_restores_identical_search_results(store: IndexStore) -> None:
    built = make_pipeline()
    built.build(make_embedded())

    loaded = make_pipeline()
    stored = store.load(loaded, embedding_model=MODEL, chunker=CHUNKER)

    query = SearchQuery(query="insulin glucose")
    before = built.retrieve(query, top_k=3).retrieved_chunks
    after = loaded.retrieve(query, top_k=3).retrieved_chunks

    # make_embedded() creates fresh UUIDs on each call, so compare content.
    assert [r.chunk.content for r in after] == [r.chunk.content for r in before]
    assert [r.retrieval_score for r in after] == pytest.approx([r.retrieval_score for r in before])
    assert stored.manifest.chunk_count == 3
    assert stored.embeddings.shape == (3, 3)


def test_parents_round_trip(tmp_path) -> None:
    store = IndexStore(tmp_path / "index")
    parent = Chunk(document_id=DOC_ID, chunk_index=0, content="A long parent passage.")
    save(store, parents=[parent])

    assert store.read().parents == [parent]


def test_load_refuses_different_embedding_model(store: IndexStore) -> None:
    with pytest.raises(IndexMismatchError, match="embedding model"):
        store.load(make_pipeline(), embedding_model="some/other-model")


def test_chunker_mismatch_warns_on_load(store: IndexStore, caplog) -> None:
    other = CHUNKER.model_copy(update={"chunk_size": 512})

    with caplog.at_level("WARNING"):
        store.load(make_pipeline(), embedding_model=MODEL, chunker=other)

    assert "chunker config" in caplog.text


def test_chunker_mismatch_is_fatal_when_strict(store: IndexStore) -> None:
    other = CHUNKER.model_copy(update={"options": {"parent_size": 2048}})

    with pytest.raises(IndexMismatchError):
        store.check_compatible(store.read_manifest(), MODEL, other, strict_chunker=True)


def test_load_refuses_unknown_schema_version(store: IndexStore) -> None:
    path = current_dir(store) / "manifest.json"
    data = json.loads(path.read_text())
    data["schema_version"] = 999
    path.write_text(json.dumps(data))

    with pytest.raises(IndexMismatchError, match="schema version"):
        store.load(make_pipeline(), embedding_model=MODEL)


def test_missing_index_raises_not_found(tmp_path) -> None:
    store = IndexStore(tmp_path / "nothing")

    assert not store.exists()
    with pytest.raises(IndexNotFoundError):
        store.load(make_pipeline(), embedding_model="x")


def test_old_unversioned_layout_asks_for_rebuild(tmp_path) -> None:
    (tmp_path / "manifest.json").write_text("{}")

    with pytest.raises(IndexNotFoundError, match="old unversioned layout"):
        IndexStore(tmp_path).read_manifest()


def test_corrupt_manifest_raises(store: IndexStore) -> None:
    (current_dir(store) / "manifest.json").write_text("{not json")

    with pytest.raises(IndexStoreError, match="Invalid index manifest"):
        store.read_manifest()


def test_truncated_chunk_file_is_detected(store: IndexStore) -> None:
    path = current_dir(store) / "chunks.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")

    with pytest.raises(IndexStoreError, match="inconsistent"):
        store.load(make_pipeline(), embedding_model=MODEL)


def test_save_rejects_count_mismatches(tmp_path) -> None:
    embedded = make_embedded()
    pipeline = make_pipeline()
    pipeline.build(embedded)
    chunks = [e.chunk for e in embedded]
    store = IndexStore(tmp_path / "i")

    with pytest.raises(IndexStoreError, match="Manifest says 5"):
        store.save(pipeline, chunks, np.zeros((3, 3)), make_manifest(count=5))
    with pytest.raises(IndexStoreError, match="2 embeddings"):
        store.save(pipeline, chunks, np.zeros((2, 3)), make_manifest())


def test_failed_save_keeps_previous_version_current(store: IndexStore) -> None:
    before = store.current_version()
    broken = Mock()
    broken.save.side_effect = RuntimeError("disk full")
    chunks = [e.chunk for e in make_embedded()]

    with pytest.raises(IndexStoreError):
        store.save(broken, chunks, np.zeros((3, 3)), make_manifest())

    assert store.current_version() == before
    assert list(store.versions_dir.glob("*.tmp")) == []


# -----------------------------
# Versions, rollback, pruning
# -----------------------------


def test_each_save_is_a_new_version(store: IndexStore) -> None:
    first = store.current_version()

    second = save(store, n=2)

    versions = store.list_versions()
    assert [v.name for v in versions] == [first, second.version]
    assert versions[-1].is_current
    assert second.previous_version == first
    assert store.read_manifest().chunk_count == 2


def test_rollback_to_previous_and_named_version(store: IndexStore) -> None:
    first = store.current_version()
    second = save(store, n=2).version
    save(store, n=1)

    assert store.rollback() == second
    assert store.rollback() == first
    assert store.read_manifest().chunk_count == 3
    with pytest.raises(IndexNotFoundError, match="oldest"):
        store.rollback()

    assert store.rollback(second) == second
    with pytest.raises(IndexNotFoundError):
        store.rollback("no-such-version")


def test_prune_keeps_newest_versions(tmp_path) -> None:
    store = IndexStore(tmp_path / "index", keep_versions=2)
    names = [save(store, n=1).version for _ in range(4)]

    assert [v.name for v in store.list_versions()] == names[-2:]


def test_prune_never_removes_current(tmp_path) -> None:
    store = IndexStore(tmp_path / "index", keep_versions=2)
    first = save(store).version
    second = save(store).version
    store.rollback(first)

    removed = IndexStore(tmp_path / "index", keep_versions=1).prune()

    assert removed == []  # first is current, second is the newest
    assert [v.name for v in store.list_versions()] == [first, second]


def test_version_names_are_validated(tmp_path) -> None:
    with pytest.raises(IndexStoreError):
        IndexStore(tmp_path).version_dir("../escape")
