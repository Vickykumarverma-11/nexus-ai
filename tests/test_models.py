"""Tests for shared data models."""

from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from nexus_ai.models import (
    DocumentMetadata,
    DocumentStatus,
    NexusAIModel,
    TimestampedModel,
)


class ExampleModel(NexusAIModel):
    name: str


def test_shared_model_strips_string_whitespace() -> None:
    model = ExampleModel(name="  Nexus AI  ")

    assert model.name == "Nexus AI"


def test_shared_model_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ExampleModel(name="Nexus AI", unexpected="value")


def test_timestamped_model_uses_utc_timestamps() -> None:
    model = TimestampedModel()

    assert model.created_at.tzinfo == UTC
    assert model.updated_at.tzinfo == UTC


def test_timestamped_model_generates_timestamps_per_instance() -> None:
    first = TimestampedModel()
    second = TimestampedModel()

    assert isinstance(first.created_at, datetime)
    assert isinstance(second.created_at, datetime)
    assert first.created_at is not second.created_at


def test_document_metadata_creates_valid_defaults() -> None:
    document = DocumentMetadata(
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )

    assert isinstance(document.document_id, UUID)
    assert document.status == DocumentStatus.PENDING
    assert document.filename == "report.pdf"
    assert document.extension == ".pdf"
    assert document.size_bytes == 1024
    assert document.created_at.tzinfo == UTC


def test_document_metadata_generates_unique_ids() -> None:
    first = DocumentMetadata(
        filename="first.txt",
        extension=".txt",
        mime_type="text/plain",
        size_bytes=10,
    )
    second = DocumentMetadata(
        filename="second.txt",
        extension=".txt",
        mime_type="text/plain",
        size_bytes=20,
    )

    assert first.document_id != second.document_id


def test_document_metadata_normalizes_extension() -> None:
    document = DocumentMetadata(
        filename="report.PDF",
        extension=".PDF",
        mime_type="application/pdf",
        size_bytes=100,
    )

    assert document.extension == ".pdf"


@pytest.mark.parametrize(
    ("filename", "extension", "size_bytes"),
    [
        ("../report.pdf", ".pdf", 100),
        ("report.txt", ".pdf", 100),
        ("report.exe", ".exe", 100),
        ("report.pdf", ".pdf", -1),
        ("", ".pdf", 100),
    ],
)
def test_document_metadata_rejects_invalid_data(
    filename: str,
    extension: str,
    size_bytes: int,
) -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            filename=filename,
            extension=extension,
            mime_type="application/pdf",
            size_bytes=size_bytes,
        )


def test_document_metadata_rejects_invalid_mime_type() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            filename="report.pdf",
            extension=".pdf",
            mime_type="invalid-mime-type",
            size_bytes=100,
        )


def test_document_metadata_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            status="unknown",
        )
