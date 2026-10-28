"""Tests for shared application exceptions."""

from nexus_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
    NexusAIError,
)


def test_base_exception_preserves_message_and_code() -> None:
    error = NexusAIError("Something failed", code="operation_failed")

    assert str(error) == "Something failed"
    assert error.message == "Something failed"
    assert error.code == "operation_failed"


def test_configuration_error_has_stable_code() -> None:
    error = ConfigurationError("Invalid configuration")

    assert isinstance(error, NexusAIError)
    assert error.code == "configuration_error"


def test_document_processing_error_has_stable_code() -> None:
    error = DocumentProcessingError("Could not parse document")

    assert isinstance(error, NexusAIError)
    assert error.code == "document_processing_error"
