import pytest

from app.evaluation.text import (
    MATCH_THRESHOLD,
    clean_text,
    coverage,
    matches_evidence,
    normalize,
    text_contains_quote,
)

PAGE = (
    "Moderate A1C goals, such as < 8 percent, are appropriate for persons with a "
    "history of severe hypoglycemia, limited life expectancy, or extensive comorbid "
    "conditions."
)


def test_clean_text_fixes_ligatures_quotes_and_hyphenation() -> None:
    raw = "eﬃcacy of “glyc-\n emic” control— overall"

    assert clean_text(raw) == 'efficacy of "glycemic" control- overall'


def test_normalize_lowercases_and_collapses_whitespace() -> None:
    assert normalize("  Insulin \n\n  THERAPY ") == "insulin therapy"


def test_full_quote_has_full_coverage() -> None:
    assert coverage(PAGE, "history of severe hypoglycemia, limited life expectancy") == 1.0


def test_unrelated_text_has_zero_coverage() -> None:
    assert coverage(PAGE, "obesity triples the risk of Alzheimer disease in adults") == 0.0


def test_half_quote_across_chunk_boundary() -> None:
    # The chunk ends halfway through the 10-token quote.
    chunk = "Moderate A1C goals, such as < 8 percent, are appropriate for persons with"
    quote = "are appropriate for persons with a history of severe hypoglycemia"

    assert coverage(chunk, quote) == 0.5
    assert not matches_evidence(chunk, "Guide", "Guide", quote)


def test_overlap_shorter_than_ngram_counts_as_nothing() -> None:
    # Four shared words could be coincidence; 5-grams are the minimum signal.
    chunk = "Moderate A1C goals, such as < 8 percent, are appropriate for persons"
    quote = "are appropriate for persons with a history of severe hypoglycemia"

    assert coverage(chunk, quote) == 0.0


def test_mostly_contained_quote_matches() -> None:
    chunk = PAGE[:150]
    quote = "A1C goals, such as < 8 percent, are appropriate for persons with a history of severe"

    assert coverage(chunk, quote) >= MATCH_THRESHOLD
    assert matches_evidence(chunk, "Guide", "Guide", quote)


def test_short_quote_needs_exact_sequence() -> None:
    assert coverage(PAGE, "8 percent") == 1.0
    assert coverage(PAGE, "percent 8") == 0.0


def test_match_requires_same_document() -> None:
    quote = "history of severe hypoglycemia, limited life expectancy"

    assert matches_evidence(PAGE, "Guide", "Guide", quote)
    assert not matches_evidence(PAGE, "Other", "Guide", quote)
    assert matches_evidence(PAGE, None, "Guide", quote)  # unknown chunk doc


def test_matching_survives_pdf_line_breaks() -> None:
    chunk = "Moderate A1C goals, such as < 8 per-\ncent, are appropriate for per-\nsons with a history"
    quote = "such as < 8 percent, are appropriate for persons with a history"

    assert coverage(chunk, quote) == 1.0


@pytest.mark.parametrize(
    "quote,expected",
    [
        ("severe hypoglycemia, limited life", True),
        ("SEVERE   hypoglycemia,\nlimited life", True),
        ("severe hypoglycaemia", False),
        ("", False),
    ],
)
def test_text_contains_quote(quote, expected) -> None:
    assert text_contains_quote(PAGE, quote) is expected
