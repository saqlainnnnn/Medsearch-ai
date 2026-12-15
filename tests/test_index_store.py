import json
from unittest.mock import Mock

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
TEXTS = [
    "Metformin is the first-line therapy for type 2 diabetes.",
    "Insulin regulates blood glucose levels.",
    "Obesity increases cardiovascular risk.",
]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
CHUNKER = ChunkerConfig(name="RecursiveChunker", chunk_size=256, chunk_overlap=32, tokenizer="tok")


def make_embedded() -> list[EmbeddedChunk]:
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
        for i, (text, vector) in enumerate(zip(TEXTS, VECTORS, strict=True))
    ]


def make_pipeline(query_vector=(0.0, 1.0, 0.0)) -> RetrievalPipeline:
    embedder = Mock()
    embedder.embed_query.return_value = list(query_vector)
    return RetrievalPipeline(
        embedder=embedder,
        hybrid_retriever=HybridRetriever(
            dense_retriever=FAISSDenseRetriever(),
            sparse_retriever=BM25Retriever(),
        ),
    )


def make_manifest(model: str = "BAAI/bge-small-en-v1.5", count: int = 3) -> IndexManifest:
    return IndexManifest(
        embedding_model=model,
        embedding_dimension=3,
        chunker=CHUNKER,
        documents=[
            IndexedDocument(source="guide.pdf", title="Guide", sha256="a" * 64, page_count=3, chunk_count=count)
        ],
        chunk_count=count,
    )


@pytest.fixture
def saved_store(tmp_path) -> IndexStore:
    embedded = make_embedded()
    pipeline = make_pipeline()
    pipeline.build(embedded)

    store = IndexStore(tmp_path / "index")
    store.save(pipeline, [e.chunk for e in embedded], make_manifest())
    return store


def test_save_writes_expected_layout(saved_store: IndexStore) -> None:
    directory = saved_store.directory

    assert (directory / "manifest.json").is_file()
    assert (directory / "chunks.jsonl").is_file()
    assert (directory / "dense" / "faiss.index").is_file()
    assert (directory / "sparse" / "bm25.json").is_file()
    assert len((directory / "chunks.jsonl").read_text().splitlines()) == 3
    assert saved_store.exists()


def test_load_restores_identical_search_results(saved_store: IndexStore) -> None:
    built = make_pipeline()
    built.build(make_embedded())

    loaded = make_pipeline()
    manifest = saved_store.load(loaded, embedding_model="BAAI/bge-small-en-v1.5", chunker=CHUNKER)

    query = SearchQuery(query="insulin glucose")
    before = built.retrieve(query, top_k=3).retrieved_chunks
    after = loaded.retrieve(query, top_k=3).retrieved_chunks

    # make_embedded() creates fresh UUIDs on each call, so compare content.
    assert [r.chunk.content for r in after] == [r.chunk.content for r in before]
    assert [r.retrieval_score for r in after] == pytest.approx(
        [r.retrieval_score for r in before]
    )
    assert manifest.chunk_count == 3


def test_load_preserves_chunk_metadata(saved_store: IndexStore) -> None:
    loaded = make_pipeline()
    saved_store.load(loaded, embedding_model="BAAI/bge-small-en-v1.5")

    top = loaded.retrieve(SearchQuery(query="insulin"), top_k=1).retrieved_chunks[0]

    assert top.chunk.source_title == "Guide"
    assert top.chunk.page_number == 2


def test_load_refuses_different_embedding_model(saved_store: IndexStore) -> None:
    with pytest.raises(IndexMismatchError, match="embedding model"):
        saved_store.load(make_pipeline(), embedding_model="some/other-model")


def test_chunker_mismatch_only_warns(saved_store: IndexStore, caplog) -> None:
    other = CHUNKER.model_copy(update={"chunk_size": 512})

    with caplog.at_level("WARNING"):
        saved_store.load(make_pipeline(), embedding_model="BAAI/bge-small-en-v1.5", chunker=other)

    assert "chunker config" in caplog.text


def test_load_refuses_unknown_schema_version(saved_store: IndexStore) -> None:
    path = saved_store.directory / "manifest.json"
    data = json.loads(path.read_text())
    data["schema_version"] = 999
    path.write_text(json.dumps(data))

    with pytest.raises(IndexMismatchError, match="schema version"):
        saved_store.load(make_pipeline(), embedding_model="BAAI/bge-small-en-v1.5")


def test_load_missing_index_raises_not_found(tmp_path) -> None:
    store = IndexStore(tmp_path / "nothing")

    assert not store.exists()
    with pytest.raises(IndexNotFoundError):
        store.load(make_pipeline(), embedding_model="x")


def test_corrupt_manifest_raises(saved_store: IndexStore) -> None:
    (saved_store.directory / "manifest.json").write_text("{not json")

    with pytest.raises(IndexStoreError, match="Invalid index manifest"):
        saved_store.read_manifest()


def test_truncated_chunk_file_is_detected(saved_store: IndexStore) -> None:
    path = saved_store.directory / "chunks.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")

    with pytest.raises(IndexStoreError, match="lists 3 chunks"):
        saved_store.load(make_pipeline(), embedding_model="BAAI/bge-small-en-v1.5")


def test_save_rejects_manifest_chunk_count_mismatch(tmp_path) -> None:
    embedded = make_embedded()
    pipeline = make_pipeline()
    pipeline.build(embedded)

    with pytest.raises(IndexStoreError, match="Manifest says 5"):
        IndexStore(tmp_path / "i").save(pipeline, [e.chunk for e in embedded], make_manifest(count=5))


def test_resave_replaces_previous_index(saved_store: IndexStore) -> None:
    embedded = make_embedded()[:2]
    pipeline = make_pipeline()
    pipeline.build(embedded)

    saved_store.save(pipeline, [e.chunk for e in embedded], make_manifest(count=2))

    assert saved_store.read_manifest().chunk_count == 2
    assert not saved_store.directory.with_name("index.tmp").exists()
    assert not saved_store.directory.with_name("index.old").exists()


def test_failed_save_keeps_previous_index(saved_store: IndexStore) -> None:
    broken = Mock()
    broken.save.side_effect = RuntimeError("disk full")
    chunks = [e.chunk for e in make_embedded()]

    with pytest.raises(IndexStoreError):
        saved_store.save(broken, chunks, make_manifest())

    assert saved_store.read_manifest().chunk_count == 3
    assert not saved_store.directory.with_name("index.tmp").exists()
