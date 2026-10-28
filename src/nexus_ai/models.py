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
    filename: str = Field(min_length=1, max_length=255)
    extension: str
    mime_type: str = Field(pattern=r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$")
    size_bytes: int = Field(ge=0)
    status: DocumentStatus = DocumentStatus.PENDING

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

    @model_validator(mode="after")
    def validate_filename_extension(self) -> "DocumentMetadata":
        """Ensure the filename and extension agree."""
        actual_extension = Path(self.filename).suffix.lower()

        if actual_extension != self.extension:
            raise ValueError("Filename extension must match the extension field")

        return self
