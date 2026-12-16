"""
StructuredPDFLoader on small PDFs generated with PyMuPDF.
"""

from pathlib import Path

import fitz
import pytest

from app.ingestion.exceptions import PDFLoadError
from app.ingestion.layout import StructuredPDFLoader
from app.ingestion.loader import PDFDocumentLoader

BODY = (
    "Screening for diabetes should begin at age 35 in adults with overweight "
    "or obesity and continue every three years when results are normal."
)


def write(page: fitz.Page, y: float, text: str, size: float = 11, bold: bool = False) -> None:
    page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")


@pytest.fixture
def pdf(tmp_path) -> Path:
    doc = fitz.open()
    for n in range(1, 5):
        page = doc.new_page()
        write(page, 30, "Zeta Running Header")  # repeated header
        write(page, 820, f"Folio {n}")  # repeated footer, number varies
        if n == 1:
            write(page, 100, "PRINCIPLE 1:", size=20, bold=True)
            write(page, 125, "Identify People with Diabetes", size=20, bold=True)
            write(page, 170, "Why screen", size=14, bold=True)
            for i in range(6):
                write(page, 200 + 15 * i, BODY[:90])
        else:
            write(page, 100, "Who to screen", size=14, bold=True)
            write(page, 130, "Table 2. Screening criteria", size=14, bold=True)
            for i in range(6):
                write(page, 160 + 15 * i, BODY[:90])
            write(page, 300, "This bold sentence is emphasis.", size=14, bold=True)
            write(page, 330, "References", bold=True)
            write(page, 350, "1. Smith J. Diabetes Care. 2018;41:13-27.")
    path = tmp_path / "guide.pdf"
    doc.save(path)
    doc.close()
    return path


def headings(pages) -> list[tuple[int, int, str]]:
    return [(p.page_number, b.level, b.text) for p in pages for b in p.blocks if b.kind == "heading"]


def test_detects_headings_with_levels(pdf: Path) -> None:
    found = headings(StructuredPDFLoader().load(pdf))

    assert (1, 1, "PRINCIPLE 1: Identify People with Diabetes") in found
    assert (1, 2, "Why screen") in found
    assert (2, 2, "Who to screen") in found


def test_captions_sentences_and_body_are_not_headings(pdf: Path) -> None:
    texts = [t for _, _, t in headings(StructuredPDFLoader().load(pdf))]

    assert not any(t.startswith("Table 2") for t in texts)
    assert "This bold sentence is emphasis." not in texts
    assert not any(BODY[:20] in t for t in texts)


def test_body_size_back_matter_title_is_a_heading(pdf: Path) -> None:
    found = headings(StructuredPDFLoader().load(pdf))

    assert any(t == "References" for _, _, t in found)


def test_running_headers_and_page_numbers_are_dropped(pdf: Path) -> None:
    pages = StructuredPDFLoader().load(pdf)

    for page in pages:
        assert "Running Header" not in page.text
        assert "Folio" not in page.text


def test_page_text_is_blocks_joined(pdf: Path) -> None:
    for page in StructuredPDFLoader().load(pdf):
        assert page.text == "\n\n".join(b.text for b in page.blocks)


def test_keeps_the_words_and_order_of_the_plain_loader(pdf: Path) -> None:
    """Evidence quotes come from page text, so the layout loader may drop
    running lines but must not reorder or rewrite anything else."""
    structured = StructuredPDFLoader().load(pdf)
    plain = PDFDocumentLoader().load(pdf)

    for s_page, p_page in zip(structured, plain, strict=True):
        running = {"Zeta", "Running", "Header", "Folio", str(p_page.page_number)}
        assert s_page.text.split() == [w for w in p_page.text.split() if w not in running]


def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(PDFLoadError):
        StructuredPDFLoader().load(tmp_path / "nope.pdf")


@pytest.mark.integration
def test_real_guideline_structure() -> None:
    pages = StructuredPDFLoader().load(Path("data/raw/Guiding-Principles.pdf"))
    texts = [t for _, _, t in headings(pages)]

    assert any(t.startswith("PRINCIPLE 1: Identify People") for t in texts)
    assert "Why screen for diabetes and prediabetes" in texts
