"""Shared data models and validation conventions."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TypeVar
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(UTC)


class NexusAIModel(BaseModel):
    """Base model with shared validation behavior."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class TimestampedModel(NexusAIModel):
    """Base model for entities that track creation and update times."""

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DocumentStatus(StrEnum):
    """Supported document processing statuses."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


T = TypeVar("T")

type MetadataValue = (
    str | int | float | bool | None | list[MetadataValue] | dict[str, MetadataValue]
)


class DocumentDeletionStatus(StrEnum):
    """Supported document deletion states."""

    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    FAILED = "failed"


class PaginationParams(NexusAIModel):
    """Validated pagination parameters."""

    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)


class PaginationMetadata(NexusAIModel):
    """Metadata describing a paginated result set."""

    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=100)
    total_items: int = Field(ge=0)
    total_pages: int = Field(ge=0)

    @property
    def has_next_page(self) -> bool:
        """Return whether another page exists."""
        return self.page < self.total_pages


class APIResponse[T](NexusAIModel):
    """Standard response envelope for API operations."""

    data: T
    message: str = "Success"


class PaginatedResponse[T](NexusAIModel):
    """Standard response envelope for paginated results."""

    data: list[T]
    pagination: PaginationMetadata
    message: str = "Success"


class DocumentMetadata(TimestampedModel):
    """Metadata describing a document managed by Nexus AI."""

    document_id: UUID = Field(default_factory=uuid4)
    organization_id: UUID
    filename: str = Field(min_length=1, max_length=255)
    extension: str
    mime_type: str = Field(pattern=r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$")
    size_bytes: int = Field(ge=0)
    status: DocumentStatus = DocumentStatus.PENDING

    source: str | None = Field(default=None, min_length=1, max_length=2048)
    checksum_sha256: str | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    error_message: str | None = Field(default=None, min_length=1, max_length=2000)
    processed_at: datetime | None = None
    deletion_status: DocumentDeletionStatus = DocumentDeletionStatus.NOT_REQUESTED
    deletion_error: str | None = Field(default=None, min_length=1, max_length=2000)
    deletion_requested_at: datetime | None = None

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        """Reject empty, path-based, or control-character filenames."""
        if (
            value in {".", ".."}
            or "/" in value
            or "\\" in value
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise ValueError("Filename must be a plain filename")

        return value

    @field_validator("extension")
    @classmethod
    def normalize_extension(cls, value: str) -> str:
        """Normalize and validate supported document extensions."""
        normalized = value.lower()

        if normalized not in {".pdf", ".txt", ".md", ".docx"}:
            raise ValueError("Unsupported document extension")

        return normalized

    @field_validator("checksum_sha256")
    @classmethod
    def normalize_checksum(cls, value: str | None) -> str | None:
        """Validate and normalize a SHA-256 checksum."""
        if value is None:
            return None

        normalized = value.lower()

        if len(normalized) != 64 or any(
            character not in "0123456789abcdef" for character in normalized
        ):
            raise ValueError("Checksum must be a valid 64-character SHA-256 hash")

        return normalized

    @field_validator("processed_at")
    @classmethod
    def validate_processed_at(cls, value: datetime | None) -> datetime | None:
        """Require timezone-aware processing timestamps."""
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("processed_at must be timezone-aware")

        return value

    @model_validator(mode="after")
    def validate_filename_extension(self) -> "DocumentMetadata":
        """Ensure the filename and extension agree."""
        actual_extension = Path(self.filename).suffix.lower()

        if actual_extension != self.extension:
            raise ValueError("Filename extension must match the extension field")

        return self

    @model_validator(mode="after")
    def validate_deletion_lifecycle(self) -> "DocumentMetadata":
        """Ensure deletion metadata matches the deletion status."""
        if self.deletion_status == DocumentDeletionStatus.NOT_REQUESTED:
            if self.deletion_error is not None:
                raise ValueError(
                    "deletion_error must be None when deletion is not requested"
                )

            if self.deletion_requested_at is not None:
                raise ValueError(
                    "deletion_requested_at must be None when deletion is not requested"
                )

        elif self.deletion_status == DocumentDeletionStatus.PENDING:
            if self.deletion_requested_at is None:
                raise ValueError(
                    "deletion_requested_at is required for pending deletion"
                )

            if self.deletion_error is not None:
                raise ValueError("deletion_error must be None for pending deletion")

        elif self.deletion_status == DocumentDeletionStatus.FAILED:
            if self.deletion_requested_at is None:
                raise ValueError(
                    "deletion_requested_at is required for failed deletion"
                )

            if self.deletion_error is None:
                raise ValueError("deletion_error is required for failed deletion")

        if self.deletion_requested_at is not None and (
            self.deletion_requested_at.tzinfo is None
            or self.deletion_requested_at.utcoffset() is None
        ):
            raise ValueError("deletion_requested_at must be timezone-aware")

        return self

    @model_validator(mode="after")
    def validate_processing_lifecycle(self) -> "DocumentMetadata":
        """Ensure processing metadata matches the document status."""
        if self.status in {DocumentStatus.PENDING, DocumentStatus.PROCESSING}:
            if self.processed_at is not None:
                raise ValueError(
                    "processed_at must be None until processing is completed"
                )

            if self.error_message is not None:
                raise ValueError(
                    "error_message must be None unless processing has failed"
                )

        elif self.status == DocumentStatus.COMPLETED:
            if self.processed_at is None:
                raise ValueError("processed_at is required for completed documents")

            if self.error_message is not None:
                raise ValueError("Completed documents cannot have an error_message")

        elif self.status == DocumentStatus.FAILED:
            if self.error_message is None:
                raise ValueError("error_message is required for failed documents")

            if self.processed_at is not None:
                raise ValueError("processed_at must be None for failed documents")

        return self


class UserIdentity(NexusAIModel):
    """Application user identity linked to an external identity provider."""

    user_id: UUID
    email: str | None = None
    display_name: str | None = None
    is_active: bool = True


class OrganizationMembership(NexusAIModel):
    """User membership in an organization."""

    membership_id: UUID
    user_id: UUID
    organization_id: UUID
    role: str = Field(default="member", min_length=1, max_length=30)
    is_active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class ChunkingConfig(NexusAIModel):
    """Configuration for document chunking."""

    chunk_size: int = Field(default=1000, ge=1)
    chunk_overlap: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        """Ensure overlap is smaller than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")

        return self


class TokenChunkingConfig(NexusAIModel):
    """Configuration for token-based document chunking."""

    max_tokens: int = Field(default=500, ge=1)
    overlap_tokens: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "TokenChunkingConfig":
        """Ensure overlap is smaller than the maximum chunk size."""
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("Token overlap must be smaller than max tokens")

        return self


class DocumentChunk(NexusAIModel):
    """A text chunk extracted from a document."""

    chunk_id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    content: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @property
    def character_count(self) -> int:
        """Return the number of characters in this chunk."""
        return len(self.content)

    @model_validator(mode="after")
    def validate_offsets(self) -> "DocumentChunk":
        """Ensure chunk offsets describe a valid text range."""
        if self.end_char <= self.start_char:
            raise ValueError("Chunk end offset must be greater than start offset")

        return self
