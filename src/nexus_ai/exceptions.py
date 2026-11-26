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


class DatabaseConnectionError(NexusAIError):
    """Raised when the application cannot connect to its database."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="database_connection_error")


class DocumentProcessingError(NexusAIError):
    """Raised when document processing fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="document_processing_error")


class DocumentStorageError(NexusAIError):
    """Raised when document storage operations fail."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="document_storage_error")


class DocumentConflictError(NexusAIError):
    """Raised when a document conflicts with an existing record."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="document_conflict")


class DocumentDeletionInProgressError(NexusAIError):
    """Raised when another worker already owns a document deletion claim."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="document_deletion_in_progress")
