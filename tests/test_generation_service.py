from unittest.mock import Mock

from app.llm.base import LLMResponse

import pytest

from app.llm.exceptions import LLMError
from app.schemas.api import MedicalAnswer
from app.schemas.document import Chunk
from app.schemas.retrieval import (
    RetrievalResult,
    RetrievedChunk,
    RetrieverType,
    SearchQuery,
)
from app.services.generation import GenerationService


def make_context(
    index: int,
    title: str = "Guiding-Principles",
    page: int | None = 3,
    page_end: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_id="00000000-0000-0000-0000-000000000001",
            chunk_index=index,
            content=f"Evidence passage {index}.",
            source_title=title,
            page_number=page,
            page_end=page_end if page_end is not None else page,
            token_count=3,
        ),
        retrieval_score=0.9,
        rank=index + 1,
        retriever=RetrieverType.HYBRID,
    )


def create_retrieval_result(n_contexts: int = 1) -> RetrievalResult:
    return RetrievalResult(
        query=SearchQuery(query="What is diabetes?"),
        retrieved_chunks=[make_context(i, page=i + 1) for i in range(n_contexts)],
        retriever=RetrieverType.HYBRID,
        latency_ms=5.0,
    )


def service_answering(text: str) -> tuple[GenerationService, Mock]:
    llm = Mock()
    llm.complete.return_value = LLMResponse(text=text, model="test-model", prompt_tokens=100, completion_tokens=10)
    return GenerationService(llm), llm


def test_generation_returns_medical_answer() -> None:
    service, _ = service_answering("Generated answer [1].")

    assert isinstance(service.generate(create_retrieval_result()), MedicalAnswer)


def test_answer_matches_llm_output() -> None:
    service, _ = service_answering("Generated answer [1].")

    assert service.generate(create_retrieval_result()).answer == "Generated answer [1]."


def test_llm_called_once() -> None:
    service, llm = service_answering("Answer")

    service.generate(create_retrieval_result())

    llm.complete.assert_called_once()


def test_prompt_numbers_contexts_with_source_and_page() -> None:
    service, llm = service_answering("Answer [1].")

    service.generate(create_retrieval_result(n_contexts=2))

    prompt = llm.complete.call_args.args[0]
    assert "[1] Source: Guiding-Principles, p. 1" in prompt
    assert "[2] Source: Guiding-Principles, p. 2" in prompt


def test_only_cited_contexts_become_citations() -> None:
    service, _ = service_answering("Fact A [3]. Fact B [1]. Fact C [3].")

    result = service.generate(create_retrieval_result(n_contexts=4))

    assert [c.context_index for c in result.citations] == [3, 1]
    assert [c.page_number for c in result.citations] == [3, 1]


def test_citation_metadata_matches_chunk() -> None:
    retrieval = RetrievalResult(
        query=SearchQuery(query="q"),
        retrieved_chunks=[make_context(0, title="NNDS 2016", page=4, page_end=5)],
        retriever=RetrieverType.HYBRID,
    )
    service, _ = service_answering("Answer [1].")

    citation = service.generate(retrieval).citations[0]

    assert citation.source_title == "NNDS 2016"
    assert citation.page_number == 4
    assert citation.page_end == 5
    assert citation.chunk_id == retrieval.retrieved_chunks[0].chunk.chunk_id
    assert citation.context_index == 1


def test_missing_title_falls_back_to_unknown() -> None:
    retrieval = RetrievalResult(
        query=SearchQuery(query="q"),
        retrieved_chunks=[make_context(0, title=None)],
        retriever=RetrieverType.HYBRID,
    )
    service, _ = service_answering("Answer [1].")

    assert service.generate(retrieval).citations[0].source_title == "Unknown"


def test_uncited_answer_is_not_grounded() -> None:
    service, _ = service_answering(
        "The available documents do not provide enough information."
    )

    result = service.generate(create_retrieval_result(n_contexts=3))

    assert result.citations == []
    assert result.grounded is False


def test_cited_answer_is_grounded() -> None:
    service, _ = service_answering("Fact [1].")

    assert service.generate(create_retrieval_result()).grounded is True


def test_out_of_range_citation_is_dropped(caplog) -> None:
    service, _ = service_answering("Fact [1]. Made-up [9].")

    with caplog.at_level("WARNING"):
        result = service.generate(create_retrieval_result(n_contexts=2))

    assert [c.context_index for c in result.citations] == [1]
    assert "do not exist" in caplog.text


def test_reasoning_is_stripped_and_not_parsed() -> None:
    service, _ = service_answering(
        "<think>Maybe [2] is relevant.</think>Final answer [1]."
    )

    result = service.generate(create_retrieval_result(n_contexts=2))

    assert result.answer == "Final answer [1]."
    assert [c.context_index for c in result.citations] == [1]


def test_reasoning_only_output_raises() -> None:
    service, _ = service_answering("<think>ran out of tokens while thinking")

    with pytest.raises(LLMError, match="LLM_MAX_TOKENS"):
        service.generate(create_retrieval_result())


def test_empty_retrieval_result() -> None:
    service, _ = service_answering("No evidence.")

    retrieval = RetrievalResult(
        query=SearchQuery(query="Unknown"),
        retrieved_chunks=[],
        retriever=RetrieverType.HYBRID,
        latency_ms=1.0,
    )

    result = service.generate(retrieval)

    assert result.answer == "No evidence."
    assert result.citations == []


def test_answer_carries_model_usage_and_cache_flag() -> None:
    service, _ = service_answering("Generated answer [1].")

    answer = service.generate(create_retrieval_result())

    assert (answer.model, answer.prompt_tokens, answer.completion_tokens, answer.llm_cached) == ("test-model", 100, 10, False)
