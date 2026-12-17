from pathlib import Path

import pytest

from app.chunking.structured import SectionAwareChunker
from app.ingestion.models import ParsedPage, TextBlock
from app.ingestion.parser import MedicalDocumentParser
from app.schemas.document import Document


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def page(number: int, *blocks: TextBlock) -> ParsedPage:
    return ParsedPage(
        page_number=number,
        text="\n\n".join(b.text for b in blocks),
        blocks=list(blocks),
    )


def heading(text: str, level: int) -> TextBlock:
    return TextBlock(text=text, kind="heading", level=level)


def body(text: str) -> TextBlock:
    return TextBlock(text=text)


def parse(*pages: ParsedPage) -> Document:
    return MedicalDocumentParser().parse(list(pages), Path("Guide.pdf"))


@pytest.fixture
def document() -> Document:
    return parse(
        page(
            1,
            body(words("intro", 60)),
            heading("PRINCIPLE 1: Screen", 1),
            heading("Why screen", 2),
            body(words("why", 120)),
        ),
        page(
            2,
            heading("Who to screen", 2),
            body(words("who", 200)),
            heading("References", 2),
            body("1. Smith J. Diabetes Care. 2018;41:13-27."),
            heading("PRINCIPLE 2: Manage", 1),
            body(words("manage", 90)),
        ),
    )


def chunker(counter, **kwargs) -> SectionAwareChunker:
    defaults = dict(chunk_size=50, chunk_overlap=5, parent_size=100, min_section_tokens=10)
    return SectionAwareChunker(counter, **{**defaults, **kwargs})


# -----------------------------
# Parser sections
# -----------------------------


def test_parser_records_section_paths_and_ranges(document: Document) -> None:
    sections = document.sections

    assert [s.path for s in sections] == [
        ["PRINCIPLE 1: Screen"],
        ["PRINCIPLE 1: Screen", "Why screen"],
        ["PRINCIPLE 1: Screen", "Who to screen"],
        ["PRINCIPLE 1: Screen", "References"],
        ["PRINCIPLE 2: Manage"],
    ]
    for s in sections:
        assert document.content[s.start_char:].startswith(s.title)
    # Sections tile the text from the first heading to the end.
    assert all(a.end_char == b.start_char for a, b in zip(sections, sections[1:]))
    assert sections[-1].end_char == len(document.content)


def test_parser_without_blocks_has_no_sections() -> None:
    doc = MedicalDocumentParser().parse([ParsedPage(1, "plain text")], Path("x.pdf"))

    assert doc.sections == []


# -----------------------------
# Chunker
# -----------------------------


def test_chunks_never_cross_sections(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter).chunk_with_parents(document)

    for chunk in children:
        prefixes = {w.rstrip("0123456789") for w in chunk.content.split() if w[-1].isdigit() and w[0].islower()}
        assert len(prefixes) <= 1, chunk.content[:80]


def test_back_matter_is_skipped(document: Document, token_counter) -> None:
    children, parents = chunker(token_counter).chunk_with_parents(document)

    assert not any("Smith" in c.content for c in children + parents)


def test_back_matter_kept_when_disabled(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter, skip_back_matter=False).chunk_with_parents(document)

    assert any("Smith" in c.content for c in children)


def test_heading_only_section_merges_into_next(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter).chunk_with_parents(document)

    first_why = next(c for c in children if "why0" in c.content)
    assert first_why.content.startswith("PRINCIPLE 1: Screen")
    assert first_why.section == "PRINCIPLE 1: Screen > Why screen"


def test_section_path_and_context_header(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter).chunk_with_parents(document)

    who = next(c for c in children if "who0" in c.content)
    assert who.section == "PRINCIPLE 1: Screen > Who to screen"
    assert who.context == "Guide > PRINCIPLE 1: Screen > Who to screen"
    assert who.index_text.startswith("Guide > PRINCIPLE 1: Screen > Who to screen\n")
    assert "Guide >" not in who.content


def test_no_context_header_when_disabled(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter, contextual_headers=False).chunk_with_parents(document)

    assert all(c.context is None and c.index_text == c.content for c in children)


def test_children_lie_inside_their_parent(document: Document, token_counter) -> None:
    children, parents = chunker(token_counter).chunk_with_parents(document)
    by_id = {p.chunk_id: p for p in parents}

    assert all(c.parent_id in by_id for c in children)
    for c in children:
        assert c.content in by_id[c.parent_id].content
    assert all(p.token_count <= 100 + 10 for p in parents)
    assert {p.parent_id for p in parents} == {None}


def test_offsets_give_correct_pages(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter).chunk_with_parents(document)

    assert next(c for c in children if "intro0" in c.content).page_number == 1
    assert next(c for c in children if "who10" in c.content).page_number == 2
    for c in children:
        assert c.content in document.content


def test_no_tiny_chunks(document: Document, token_counter) -> None:
    children, _ = chunker(token_counter).chunk_with_parents(document)

    assert min(c.token_count for c in children) >= 10


def test_table_of_contents_is_skipped(token_counter) -> None:
    toc = "\n".join(f"Chapter {i} ........ {i * 3}" for i in range(8))
    doc = parse(page(1, heading("Report", 1), body(toc), heading("Methods", 2), body(words("m", 40))))

    children, _ = chunker(token_counter).chunk_with_parents(doc)

    assert not any("........" in c.content for c in children)
    assert any("m0" in c.content for c in children)


def test_document_without_sections_is_one_unit(token_counter) -> None:
    doc = MedicalDocumentParser().parse([ParsedPage(1, words("w", 120))], Path("x.pdf"))

    children, parents = chunker(token_counter).chunk_with_parents(doc)

    assert len(parents) == 2
    assert all(c.section is None for c in children)
    assert children[0].context == "x"


def test_config_records_options(token_counter) -> None:
    config = chunker(token_counter).config

    assert config.name == "SectionAwareChunker"
    assert config.options["parent_size"] == 100
    assert config.options["contextual_headers"] is True


def test_invalid_sizes_rejected(token_counter) -> None:
    with pytest.raises(ValueError):
        SectionAwareChunker(token_counter, chunk_size=100, parent_size=50)
    with pytest.raises(ValueError):
        SectionAwareChunker(token_counter, chunk_size=50, chunk_overlap=50)
