from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from app.cli import main as cli_main
from app.config.settings import Settings
from app.indexing.store import IndexStore
from app.retrieval.parents import ParentExpander, ParentStore
from app.schemas.document import Chunk
from app.schemas.index import ChunkerConfig, IndexedDocument, IndexManifest
from app.schemas.retrieval import RetrievalResult, RetrievedChunk, RetrieverType, SearchQuery
from app.services.search import SearchService

DOC_ID = "00000000-0000-0000-0000-000000000001"


def parent(name: str) -> Chunk:
    return Chunk(document_id=DOC_ID, chunk_index=0, content=f"parent {name}")


def child(index: int, parent_chunk: Chunk | None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_id=DOC_ID,
            chunk_index=index,
            content=f"child {index}",
            parent_id=parent_chunk.chunk_id if parent_chunk else None,
        ),
        retrieval_score=1.0 / (index + 1),
        rank=index + 1,
        retriever=RetrieverType.HYBRID,
    )


# -----------------------------
# Parent expansion
# -----------------------------


def test_expander_dedupes_parents_in_rank_order() -> None:
    a, b = parent("a"), parent("b")
    expander = ParentExpander(ParentStore([a, b]))

    result = expander.expand([child(0, a), child(1, a), child(2, b), child(3, None)], top_k=5)

    assert [r.chunk.content for r in result] == ["parent a", "parent b", "child 3"]
    assert [r.rank for r in result] == [1, 2, 3]
    assert result[0].retrieval_score == 1.0  # best child's score


def test_expander_stops_at_top_k_distinct() -> None:
    a, b = parent("a"), parent("b")
    expander = ParentExpander(ParentStore([a, b]))

    result = expander.expand([child(0, a), child(1, a), child(2, b)], top_k=1)

    assert [r.chunk.content for r in result] == ["parent a"]


def test_unknown_parent_id_falls_back_to_child() -> None:
    orphan = child(0, parent("gone"))

    result = ParentExpander(ParentStore()).expand([orphan], top_k=3)

    assert result[0].chunk.content == "child 0"


def test_search_service_reranks_all_candidates_before_expanding() -> None:
    a, b, c = parent("a"), parent("b"), parent("c")
    candidates = [child(0, a), child(1, a), child(2, a), child(3, b), child(4, c)]
    pipeline = Mock()
    query = SearchQuery(query="q")
    pipeline.retrieve.return_value = RetrievalResult(
        query=query, retrieved_chunks=candidates, retriever=RetrieverType.HYBRID, latency_ms=1.0
    )
    reranker = Mock()
    reranker.rerank.side_effect = lambda query, chunks, top_k: list(chunks) if top_k is None else list(chunks)[:top_k]

    service = SearchService(
        pipeline, reranker, candidate_k=5, final_k=2,
        expander=ParentExpander(ParentStore([a, b, c])),
    )
    result = service.search(query)

    # Three children of `a` rank first; truncating to final_k children
    # before expanding would have left a single parent.
    assert reranker.rerank.call_args.kwargs["top_k"] is None
    assert [r.chunk.content for r in result.retrieved_chunks] == ["parent a", "parent b"]


# -----------------------------
# Settings
# -----------------------------


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, cerebras_api_key=None, groq_api_key=None, **overrides)


def test_parent_child_needs_section_chunker() -> None:
    with pytest.raises(ValueError, match="parent_child_retrieval"):
        settings(chunker="recursive", parent_child_retrieval=True)


def test_section_chunker_needs_layout_loader() -> None:
    with pytest.raises(ValueError, match="pdf_loader"):
        settings(chunker="section", pdf_loader="plain")


def test_parent_size_must_cover_chunk_size() -> None:
    with pytest.raises(ValueError, match="parent_chunk_tokens"):
        settings(chunk_size_tokens=256, parent_chunk_tokens=128)


# -----------------------------
# CLI
# -----------------------------


def save_version(store: IndexStore, n: int) -> str:
    chunks = [Chunk(document_id=DOC_ID, chunk_index=i, content=f"c{i}") for i in range(n)]
    manifest = IndexManifest(
        embedding_model="m",
        embedding_dimension=2,
        chunker=ChunkerConfig(name="SectionAwareChunker", chunk_size=256, chunk_overlap=32),
        documents=[IndexedDocument(document_id=uuid4(), source="a.pdf", title="a", sha256="a" * 64, page_count=1, chunk_count=n)],
        chunk_count=n,
    )
    return store.save(Mock(), chunks, np.zeros((n, 2)), manifest).version


def test_cli_list_and_rollback(tmp_path, capsys) -> None:
    config = settings(index_dir=str(tmp_path / "idx"))
    store = IndexStore(tmp_path / "idx")
    first = save_version(store, 2)
    second = save_version(store, 3)

    assert cli_main(["index", "list"], config=config) == 0
    listing = capsys.readouterr().out.splitlines()
    assert listing[0].startswith(f"  {first}")
    assert listing[1].startswith(f"* {second}")
    assert "3 chunks" in listing[1]

    assert cli_main(["index", "rollback"], config=config) == 0
    assert store.current_version() == first
    assert f"{second} -> {first}" in capsys.readouterr().out


def test_cli_rollback_without_older_version_fails(tmp_path, capsys) -> None:
    config = settings(index_dir=str(tmp_path / "idx"))
    save_version(IndexStore(tmp_path / "idx"), 1)

    assert cli_main(["index", "rollback"], config=config) == 1
    assert "oldest" in capsys.readouterr().err


def test_cli_list_empty(tmp_path, capsys) -> None:
    config = settings(index_dir=str(tmp_path / "none"))

    assert cli_main(["index", "list"], config=config) == 0
    assert "No index versions" in capsys.readouterr().out
