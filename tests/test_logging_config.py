"""Tests for application logging configuration."""

import json
import logging

import pytest

from nexus_ai.logging_config import JSONFormatter, configure_logging
from nexus_ai.request_context import get_request_id, request_context


def test_request_context_generates_and_restores_id() -> None:
    assert get_request_id() is None

    with request_context() as request_id:
        assert get_request_id() == request_id
        assert request_id

    assert get_request_id() is None


def test_request_context_uses_provided_id() -> None:
    with request_context("test-request-123") as request_id:
        assert request_id == "test-request-123"
        assert get_request_id() == "test-request-123"

    assert get_request_id() is None


def test_request_context_restores_previous_id() -> None:
    with request_context("outer-request"):
        with request_context("inner-request"):
            assert get_request_id() == "inner-request"

        assert get_request_id() == "outer-request"

    assert get_request_id() is None


def test_json_formatter_outputs_structured_log() -> None:
    record = logging.LogRecord(
        name="nexus_ai.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Processing started",
        args=(),
        exc_info=None,
    )

    with request_context("request-456"):
        output = JSONFormatter().format(record)

    data = json.loads(output)

    assert data["level"] == "INFO"
    assert data["logger"] == "nexus_ai.test"
    assert data["message"] == "Processing started"
    assert data["request_id"] == "request-456"
    assert "timestamp" in data


def test_json_formatter_includes_exception_details() -> None:
    record = logging.LogRecord(
        name="nexus_ai.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Processing failed",
        args=(),
        exc_info=None,
    )

    try:
        raise ValueError("invalid document")
    except ValueError:
        record.exc_info = __import__("sys").exc_info()

    output = JSONFormatter().format(record)
    data = json.loads(output)

    assert data["message"] == "Processing failed"
    assert "ValueError: invalid document" in data["exception"]


def test_configure_logging_sets_expected_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nexus_ai.settings import get_settings

    monkeypatch.setenv("NEXUS_LOG_LEVEL", "DEBUG")
    get_settings.cache_clear()

    try:
        configure_logging()

        assert logging.getLogger().level == logging.DEBUG
        assert any(
            isinstance(handler.formatter, JSONFormatter)
            for handler in logging.getLogger().handlers
        )
    finally:
        get_settings.cache_clear()
