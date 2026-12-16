import random
from collections import Counter

import pytest

from app.evaluation.datagen.sampler import (
    PageText,
    allocate,
    is_eligible,
    passage_from_page,
    sample_passages,
)

SENTENCE = "Patients with diabetes should receive structured education about self-management. "


def page(doc: str, number: int, text: str | None = None, raw: str | None = None) -> PageText:
    text = text if text is not None else SENTENCE * 20
    return PageText(doc=doc, page=number, text=text, raw=raw if raw is not None else text)


def test_allocate_is_proportional_with_floor_and_exact_total() -> None:
    counts = allocate({"big": 90, "medium": 60, "small": 5}, total=100, min_share=0.08)

    assert sum(counts.values()) == 100
    assert counts["small"] >= 8
    assert counts["big"] > counts["medium"] > counts["small"]


def test_allocate_ignores_empty_keys() -> None:
    assert allocate({"a": 3, "b": 0}, total=4, min_share=0.1) == {"a": 4, "b": 0}


def test_short_pages_are_ineligible() -> None:
    assert not is_eligible(page("d", 1, text="Too short."))
    assert is_eligible(page("d", 1))


def test_reference_pages_are_ineligible() -> None:
    refs = " ".join(f"Smith J, et al. Diabetes care. 20{i:02d};12:34. doi:10.1/x{i}" for i in range(30))

    assert not is_eligible(page("d", 1, text=refs))


def test_table_of_contents_is_ineligible() -> None:
    toc_raw = "\n".join(f"Chapter {i} title ........ {i * 3}" for i in range(40))
    toc_text = " ".join(toc_raw.split())

    assert not is_eligible(page("d", 1, text=toc_text, raw=toc_raw))


def test_passage_is_whole_sentences_within_bounds() -> None:
    p = page("d", 1)

    text = passage_from_page(p, random.Random(3), min_words=20, max_words=60)

    assert 20 <= len(text.split()) <= 60
    assert text.endswith(".")
    assert text in p.text


def test_passage_falls_back_to_word_window_for_tables() -> None:
    table = " ".join(f"{i} 12.5 % 30.1 %" for i in range(100))  # no sentence boundaries
    p = page("d", 1, text=table)

    text = passage_from_page(p, random.Random(1), max_words=50)

    assert len(text.split()) == 50
    assert text in p.text


def test_sample_passages_covers_documents_and_pages() -> None:
    pages = [page("A", i) for i in range(1, 41)] + [page("B", i) for i in range(1, 4)]

    passages = sample_passages(pages, total=20, rng=random.Random(0), min_doc_share=0.1)

    per_doc = Counter(p.doc for p in passages)
    assert sum(per_doc.values()) == 20
    assert per_doc["B"] >= 2
    a_pages = sorted(p.page for p in passages if p.doc == "A")
    # Stratified: picks spread across the whole document, not just its start.
    assert a_pages[0] <= 10 and a_pages[-1] >= 30


def test_sampling_is_deterministic_for_a_seed() -> None:
    pages = [page("A", i) for i in range(1, 30)]

    first = sample_passages(pages, 10, random.Random(5))
    second = sample_passages(pages, 10, random.Random(5))

    assert first == second


@pytest.mark.integration
def test_real_corpus_sampling() -> None:
    from pathlib import Path

    from app.evaluation.datagen.sampler import load_pages
    from app.ingestion.cleaner import MedicalTextCleaner
    from app.ingestion.loader import PDFDocumentLoader

    pdfs = sorted(Path("data/raw").glob("*.pdf"))
    pages = load_pages(pdfs, PDFDocumentLoader(), MedicalTextCleaner())
    passages = sample_passages(pages, 50, random.Random(13))

    assert len(passages) == 50
    assert len({p.doc for p in passages}) == len(pdfs)
