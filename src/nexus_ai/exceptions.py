"""Shared application exceptions for Nexus AI."""


class NexusAIError(Exception):
    """Base exception for expected application-level errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "nexus_ai_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ConfigurationError(NexusAIError):
    """Raised when application configuration is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="configuration_error")


class DocumentProcessingError(NexusAIError):
    """Raised when document processing fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="document_processing_error")
