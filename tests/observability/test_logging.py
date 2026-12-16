import io
import json
import logging

import pytest

from app.observability.context import new_request_id, request_context
from app.observability.logging import build_handler


@pytest.fixture
def capture():
    """A logger writing through the app's handler into a buffer."""

    def make(fmt: str):
        stream = io.StringIO()
        logger = logging.getLogger(f"test.obs.{fmt}")
        logger.handlers = [build_handler(fmt, stream)]
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        return logger, stream

    return make


def lines(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_json_lines_carry_request_id_and_extra_fields(capture) -> None:
    logger, stream = capture("json")

    with request_context("req-123"):
        logger.info("answered in %.1fms", 12.34, extra={"route": "/query", "status": 200})
    logger.info("outside")

    first, second = lines(stream)
    assert first["message"] == "answered in 12.3ms"
    assert first["request_id"] == "req-123"
    assert first["route"] == "/query" and first["status"] == 200
    assert first["level"] == "INFO" and first["logger"] == "test.obs.json"
    assert first["ts"].endswith("+00:00")
    assert second["request_id"] == "-"


def test_pii_is_redacted_in_message_args_and_extra(capture) -> None:
    logger, stream = capture("json")

    logger.warning("question from %s", "pat@example.com", extra={"question": "my MRN: 448812"})

    (record,) = lines(stream)
    assert record["message"] == "question from [EMAIL]"
    assert record["question"] == "my [MRN]"


def test_exception_text_is_redacted(capture) -> None:
    logger, stream = capture("json")

    try:
        raise ValueError("bad input from pat@example.com")
    except ValueError:
        logger.exception("failed")

    (record,) = lines(stream)
    assert "ValueError" in record["exception"]
    assert "pat@example.com" not in record["exception"]


def test_text_format_includes_request_id_and_redacts(capture) -> None:
    logger, stream = capture("text")

    with request_context("abc"):
        logger.info("mail %s", "a@b.co")

    out = stream.getvalue()
    assert "| abc |" in out
    assert "[EMAIL]" in out and "a@b.co" not in out


def test_request_ids() -> None:
    assert new_request_id("gateway-42.a:b") == "gateway-42.a:b"
    generated = new_request_id("bad id\nwith newline")
    assert len(generated) == 32 and generated.isalnum()
    assert new_request_id("x" * 65) != "x" * 65
    assert new_request_id(None) != new_request_id(None)
