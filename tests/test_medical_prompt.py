from app.prompts.medical_prompt import (
    SYSTEM_PROMPT,
    build_medical_prompt,
)
from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType


def create_chunk(index: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_id="00000000-0000-0000-0000-000000000001",
            chunk_index=index,
            content=f"Medical context {index}",
            token_count=2,
        ),
        retrieval_score=1.0,
        rank=index + 1,
        retriever=RetrieverType.HYBRID,
    )


def test_system_prompt_present() -> None:
    prompt = build_medical_prompt(
        question="What is diabetes?",
        contexts=[],
    )

    assert SYSTEM_PROMPT in prompt


def test_question_present() -> None:
    prompt = build_medical_prompt(
        question="What is diabetes?",
        contexts=[],
    )

    assert "What is diabetes?" in prompt


def test_single_context_present() -> None:
    prompt = build_medical_prompt(
        question="Question",
        contexts=[create_chunk(0)],
    )

    assert "Medical context 0" in prompt


def test_multiple_contexts_present() -> None:
    prompt = build_medical_prompt(
        question="Question",
        contexts=[
            create_chunk(0),
            create_chunk(1),
        ],
    )

    assert "Medical context 0" in prompt
    assert "Medical context 1" in prompt


def test_context_numbering() -> None:
    prompt = build_medical_prompt(
        question="Question",
        contexts=[
            create_chunk(0),
            create_chunk(1),
        ],
    )

    assert "[1] Source:" in prompt
    assert "[2] Source:" in prompt


def test_empty_context_is_valid() -> None:
    prompt = build_medical_prompt(
        question="Question",
        contexts=[],
    )

    assert isinstance(prompt, str)
    assert len(prompt) > 0

def test_source_label_includes_title_and_page() -> None:
    chunk = RetrievedChunk(
        chunk=Chunk(
            document_id="00000000-0000-0000-0000-000000000001",
            chunk_index=0,
            content="HbA1c target below 7%.",
            source_title="Guiding-Principles",
            page_number=12,
        ),
        retrieval_score=1.0,
        rank=1,
        retriever=RetrieverType.HYBRID,
    )

    prompt = build_medical_prompt(question="Q", contexts=[chunk])

    assert "[1] Source: Guiding-Principles, p. 12\nHbA1c target below 7%." in prompt


def test_source_label_shows_page_range() -> None:
    from app.prompts.medical_prompt import format_source_label

    chunk = Chunk(
        document_id="00000000-0000-0000-0000-000000000001",
        chunk_index=0,
        content="x",
        source_title="NNDS",
        page_number=4,
        page_end=5,
    )

    assert format_source_label(chunk) == "NNDS, pp. 4-5"


def test_source_label_without_page_or_title() -> None:
    from app.prompts.medical_prompt import format_source_label

    chunk = Chunk(
        document_id="00000000-0000-0000-0000-000000000001",
        chunk_index=0,
        content="x",
    )

    assert format_source_label(chunk) == "Unknown source"


def test_prompt_instructs_inline_citations() -> None:
    assert "[2]" in SYSTEM_PROMPT
    assert "do not cite" in SYSTEM_PROMPT.lower()
