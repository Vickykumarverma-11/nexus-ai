"""Centralized structured logging configuration for Nexus AI."""

import json
import logging
from datetime import UTC, datetime

from nexus_ai.request_context import get_request_id
from nexus_ai.settings import get_settings


class JSONFormatter(logging.Formatter):
    """Format log records as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Convert a log record into a JSON string."""
        log_entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry)


def configure_logging() -> None:
    """Configure application-wide structured console logging."""
    settings = get_settings()
    root_logger = logging.getLogger()

    logging.basicConfig(
        level=settings.log_level,
        format="%(message)s",
    )

    root_logger.setLevel(settings.log_level)

    formatter = JSONFormatter()

    for handler in root_logger.handlers:
        handler.setFormatter(formatter)
