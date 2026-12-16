"""
Structured logging.

Two formats, chosen by LOG_FORMAT:

- json: one JSON object per line (ts, level, logger, message,
  request_id, any `extra=` fields, exception). For log shippers.
- text: the human-readable format used before, plus the request ID.

Every record passes two filters on the handler: one stamps the current
request ID, the other redacts PII from the rendered message, from extra
fields and from exception text. Filters sit on the handler, not the
root logger, so records from third-party loggers are covered too.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, Literal

from app.observability.context import get_request_id
from app.observability.redaction import redact, redact_data

LogFormat = Literal["json", "text"]

TEXT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(request_id)s | %(message)s"

# Attributes every LogRecord has; anything else came from `extra=`.
_STANDARD_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys()
) | {"message", "asctime", "request_id", "taskName"}


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS}


class RequestIdFilter(logging.Filter):
    """Adds `record.request_id` ("-" outside a request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class RedactionFilter(logging.Filter):
    """
    Renders the message (msg % args) and redacts it, so an identifier
    passed as a %-argument is caught too. Extra fields are redacted in
    place; exception text is redacted when formatted (see formatters).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a broken format string must not drop the record
            message = str(record.msg)
        record.msg = redact(message)
        record.args = None
        for key, value in _extra_fields(record).items():
            setattr(record, key, redact_data(value))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id(),
        }
        payload.update(_extra_fields(record))
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


class RedactingTextFormatter(logging.Formatter):
    def formatException(self, ei) -> str:  # noqa: N802 (stdlib name)
        return redact(super().formatException(ei))


def build_handler(fmt: LogFormat = "json", stream=None) -> logging.Handler:
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.addFilter(RequestIdFilter())
    handler.addFilter(RedactionFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else RedactingTextFormatter(TEXT_FORMAT))
    return handler


def configure_logging(level: str = "INFO", fmt: LogFormat = "json") -> None:
    """Replace the root handlers with one structured, redacting handler."""
    logging.basicConfig(level=level, handlers=[build_handler(fmt)], force=True)
