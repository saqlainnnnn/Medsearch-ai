import pytest

from app.observability.redaction import redact, redact_data


@pytest.mark.parametrize(
    ("text", "placeholder"),
    [
        ("contact me at jane.doe+rx@example.org please", "[EMAIL]"),
        ("call 555-123-4567 tomorrow", "[PHONE]"),
        ("call (555) 123-4567 tomorrow", "[PHONE]"),
        ("call +44 20 7946 0958 tomorrow", "[PHONE]"),
        ("SSN 123-45-6789 on file", "[SSN]"),
        ("card 4111 1111 1111 1111 expired", "[CARD]"),
        ("my MRN: 448812 is attached", "[MRN]"),
        ("Patient ID #A-99812 has diabetes", "[MRN]"),
        ("DOB: 03/04/1961, type 2 diabetes", "[DOB]"),
        ("born on March 4, 1961 with neuropathy", "[DOB]"),
        ("from 192.168.10.24 at noon", "[IP]"),
    ],
)
def test_identifiers_are_replaced(text: str, placeholder: str) -> None:
    out = redact(text)

    assert placeholder in out
    # The digits / address of the identifier are gone.
    for token in ("jane.doe", "4567", "6789", "1111 1111", "448812", "99812", "1961", "192.168"):
        if token in text:
            assert token not in out


@pytest.mark.parametrize(
    "text",
    [
        "POST /query 200 1873.4ms",
        "index version 20261216T013300-9573f0 loaded (401 chunks, 166 parents)",
        "449 passed, 8 skipped in 8.62s",
        "HbA1c below 7.0% (53 mmol/mol); recall@5 = 0.75",
        "Guiding-Principles p. 8-9, section 4.2.1",
        "screen every 1-2 years from age 35 to 70",
        "published 2016-03-04",  # a date without a birth label is not PII here
        "1234567890123456",  # 16 digits failing the Luhn check: not a card
    ],
)
def test_ordinary_text_is_untouched(text: str) -> None:
    assert redact(text) == text


def test_redact_data_walks_nested_structures() -> None:
    data = {"question": "email a@b.co", "items": ["ok", ("x@y.io", 3)], "n": 5, "flag": None}

    out = redact_data(data)

    assert out == {"question": "email [EMAIL]", "items": ["ok", ("[EMAIL]", 3)], "n": 5, "flag": None}
    assert data["question"] == "email a@b.co"  # input not mutated
