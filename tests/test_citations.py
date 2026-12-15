import pytest

from app.services.citations import parse_citations, strip_reasoning


@pytest.mark.parametrize(
    "text,n,expected",
    [
        ("Metformin is first-line [1].", 3, [1]),
        ("A [2]. B [1]. C [2].", 3, [2, 1]),  # first-use order, deduplicated
        ("A [1][3].", 3, [1, 3]),
        ("A [1, 3].", 3, [1, 3]),
        ("A [1; 2].", 3, [1, 2]),
        ("A [2-4].", 5, [2, 3, 4]),
        ("A [2–4].", 5, [2, 3, 4]),  # en dash
        ("A [ 2 ].", 3, [2]),
        ("No citations here.", 3, []),
        ("See [Table 1] and [a].", 3, []),  # non-numeric brackets ignored
    ],
)
def test_parse_valid_markers(text: str, n: int, expected: list[int]) -> None:
    assert parse_citations(text, n_contexts=n).used == expected


def test_out_of_range_markers_are_reported_not_used() -> None:
    parsed = parse_citations("A [1]. B [7]. C [0].", n_contexts=3)

    assert parsed.used == [1]
    assert parsed.invalid == [7, 0]


def test_no_contexts_means_every_marker_is_invalid() -> None:
    parsed = parse_citations("A [1].", n_contexts=0)

    assert parsed.used == []
    assert parsed.invalid == [1]


def test_absurd_range_is_not_expanded() -> None:
    parsed = parse_citations("A [1-9999].", n_contexts=5)

    assert parsed.used == [1]
    assert parsed.invalid == [9999]


def test_strip_reasoning_removes_think_block() -> None:
    raw = "<think>Context [3] looks relevant.</think>\nThe answer is X [1]."

    assert strip_reasoning(raw) == "The answer is X [1]."


def test_strip_reasoning_removes_unclosed_think() -> None:
    assert strip_reasoning("<think>still thinking [2] ...") == ""


def test_strip_reasoning_leaves_plain_text() -> None:
    assert strip_reasoning("  Plain answer [1].  ") == "Plain answer [1]."
