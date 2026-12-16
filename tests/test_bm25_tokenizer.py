import pytest

from app.retrieval.sparse.tokenizer import STOPWORDS, TOKENIZER_VERSION, tokenize


def test_punctuation_is_stripped() -> None:
    assert tokenize("diabetes,") == tokenize("diabetes") == tokenize("(Diabetes)") == ["diabet"]


def test_inflections_share_a_stem() -> None:
    assert tokenize("screening") == tokenize("screened") == tokenize("screens")
    assert tokenize("recommendations") == tokenize("recommendation")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("HbA1c ≥7.0%", ["hba1c", "7.0"]),
        ("A1C below 53 mmol/mol", ["a1c", "below", "53", "mmol", "mol"]),
        ("eGFR<45", ["egfr", "45"]),
        ("1,500 adults in 2016", ["1,500", "adult", "2016"]),
        ("self-management", ["self", "manag"]),
        ("type 2 diabetes", ["type", "2", "diabet"]),
    ],
)
def test_medical_terms_and_numbers(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_function_words_are_dropped_but_content_words_kept() -> None:
    tokens = tokenize("What is the recommended dose of metformin for the patient?")

    assert tokens == ["recommend", "dose", "metformin", "patient"]
    assert "patient" not in STOPWORDS and "diabetes" not in STOPWORDS


def test_unicode_is_normalised() -> None:
    # Full-width letters and the "ﬁ" ligature come out of some PDFs.
    assert tokenize("ＨｂＡ１ｃ") == tokenize("HbA1c")
    assert tokenize("ﬁbrosis") == tokenize("fibrosis")


def test_empty_and_stopword_only_text() -> None:
    assert tokenize("") == []
    assert tokenize("what is the") == []


def test_version_names_the_pipeline() -> None:
    assert TOKENIZER_VERSION.endswith("-v2")
