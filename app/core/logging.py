from app.config import settings
from app.observability.logging import LogFormat, configure_logging


def setup_logging(default_format: LogFormat = "json") -> None:
    """
    Configure application-wide logging from settings (LOG_LEVEL,
    LOG_FORMAT). `default_format` applies when LOG_FORMAT is unset: the
    API uses json, command-line tools text. See app.observability.logging.
    """
    configure_logging(level=settings.log_level, fmt=settings.log_format or default_format)
