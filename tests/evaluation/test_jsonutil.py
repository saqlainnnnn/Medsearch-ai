import pytest

from app.evaluation.jsonutil import JSONExtractionError, extract_json_object


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Here you go:\n{"a": 1}\nThanks!',
        '<think>{"a": 2} maybe</think>{"a": 1}',
    ],
)
def test_extracts_object(text) -> None:
    assert extract_json_object(text) == {"a": 1}


@pytest.mark.parametrize("text", ["no json", "[1, 2]", '{"a": '])
def test_raises_when_no_object(text) -> None:
    with pytest.raises(JSONExtractionError):
        extract_json_object(text)


def test_bare_array_is_wrapped_as_items() -> None:
    assert extract_json_object('[{"a": 1}]') == {"items": [{"a": 1}]}
