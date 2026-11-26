"""Tests for shared data models."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from nexus_ai.models import (
    ChunkingConfig,
    DocumentChunk,
    DocumentMetadata,
    DocumentStatus,
    NexusAIModel,
    TimestampedModel,
    TokenChunkingConfig,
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
    organization_id = uuid4()
    document = DocumentMetadata(
        organization_id=organization_id,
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
    assert document.organization_id == organization_id


def test_document_metadata_generates_unique_ids() -> None:
    organization_id = uuid4()
    first = DocumentMetadata(
        organization_id=organization_id,
        filename="first.txt",
        extension=".txt",
        mime_type="text/plain",
        size_bytes=10,
    )
    second = DocumentMetadata(
        organization_id=organization_id,
        filename="second.txt",
        extension=".txt",
        mime_type="text/plain",
        size_bytes=20,
    )

    assert first.document_id != second.document_id


def test_document_metadata_normalizes_extension() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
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
            organization_id=uuid4(),
            filename=filename,
            extension=extension,
            mime_type="application/pdf",
            size_bytes=size_bytes,
        )


def test_document_metadata_rejects_invalid_mime_type() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="invalid-mime-type",
            size_bytes=100,
        )


def test_document_metadata_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            status="unknown",
        )


def test_chunking_config_uses_valid_defaults() -> None:
    config = ChunkingConfig()

    assert config.chunk_size == 1000
    assert config.chunk_overlap == 200


def test_chunking_config_accepts_custom_values() -> None:
    config = ChunkingConfig(chunk_size=500, chunk_overlap=100)

    assert config.chunk_size == 500
    assert config.chunk_overlap == 100


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunking_config_rejects_invalid_values(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_token_chunking_config_uses_valid_defaults() -> None:
    config = TokenChunkingConfig()

    assert config.max_tokens == 500
    assert config.overlap_tokens == 50


def test_token_chunking_config_accepts_custom_values() -> None:
    config = TokenChunkingConfig(max_tokens=1000, overlap_tokens=100)

    assert config.max_tokens == 1000
    assert config.overlap_tokens == 100


@pytest.mark.parametrize(
    ("max_tokens", "overlap_tokens"),
    [
        (0, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_token_chunking_config_rejects_invalid_values(
    max_tokens: int,
    overlap_tokens: int,
) -> None:
    with pytest.raises(ValidationError):
        TokenChunkingConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )


def test_document_chunk_creates_valid_defaults() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )

    chunk = DocumentChunk(
        document_id=document.document_id,
        content="Artificial intelligence is a technology.",
        chunk_index=0,
        start_char=0,
        end_char=42,
    )

    assert isinstance(chunk.chunk_id, UUID)
    assert chunk.document_id == document.document_id
    assert chunk.chunk_index == 0
    assert chunk.start_char == 0
    assert chunk.end_char == 42


def test_document_chunk_generates_unique_ids() -> None:
    document_id = UUID("12345678-1234-5678-1234-567812345678")

    first = DocumentChunk(
        document_id=document_id,
        content="First chunk",
        chunk_index=0,
        start_char=0,
        end_char=11,
    )

    second = DocumentChunk(
        document_id=document_id,
        content="Second chunk",
        chunk_index=1,
        start_char=11,
        end_char=23,
    )

    assert first.chunk_id != second.chunk_id


@pytest.mark.parametrize(
    ("chunk_index", "start_char", "end_char"),
    [
        (-1, 0, 10),
        (0, -1, 10),
        (0, 10, 10),
        (0, 20, 10),
        (0, 0, 0),
    ],
)
def test_document_chunk_rejects_invalid_offsets(
    chunk_index: int,
    start_char: int,
    end_char: int,
) -> None:
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id=UUID("12345678-1234-5678-1234-567812345678"),
            content="Sample content",
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
        )


def test_document_chunk_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id=UUID("12345678-1234-5678-1234-567812345678"),
            content="",
            chunk_index=0,
            start_char=0,
            end_char=1,
        )


def test_document_chunk_has_empty_metadata_by_default() -> None:
    chunk = DocumentChunk(
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        content="Artificial intelligence",
        chunk_index=0,
        start_char=0,
        end_char=23,
    )

    assert chunk.metadata == {}


def test_document_chunk_accepts_source_metadata() -> None:
    chunk = DocumentChunk(
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        content="Artificial intelligence",
        chunk_index=0,
        start_char=0,
        end_char=23,
        metadata={
            "source": "report.pdf",
            "page_number": 2,
            "section": "Introduction",
        },
    )

    assert chunk.metadata["source"] == "report.pdf"
    assert chunk.metadata["page_number"] == 2
    assert chunk.metadata["section"] == "Introduction"


def test_document_chunk_calculates_character_count() -> None:
    chunk = DocumentChunk(
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        content="Hello Nexus AI",
        chunk_index=0,
        start_char=0,
        end_char=14,
    )

    assert chunk.character_count == 14


def test_document_metadata_accepts_extended_metadata() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
        status=DocumentStatus.COMPLETED,
        source="user_upload",
        checksum_sha256="a" * 64,
        metadata={
            "organization_id": "org_123",
            "category": "research",
            "tags": ["AI", "RAG"],
            "settings": {"language": "en"},
        },
        error_message=None,
        processed_at=datetime.now(UTC),
    )

    assert document.source == "user_upload"
    assert document.checksum_sha256 == "a" * 64
    assert document.metadata["organization_id"] == "org_123"
    assert document.metadata["tags"] == ["AI", "RAG"]
    assert document.metadata["settings"] == {"language": "en"}
    assert document.processed_at is not None


def test_document_metadata_uses_defaults_for_optional_fields() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )

    assert document.source is None
    assert document.checksum_sha256 is None
    assert document.metadata == {}
    assert document.error_message is None
    assert document.processed_at is None


def test_document_metadata_normalizes_checksum() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        checksum_sha256="A" * 64,
    )

    assert document.checksum_sha256 == "a" * 64


@pytest.mark.parametrize(
    "checksum",
    [
        "invalid",
        "a" * 63,
        "a" * 65,
        "g" * 64,
    ],
)
def test_document_metadata_rejects_invalid_checksum(checksum: str) -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            checksum_sha256=checksum,
        )


@pytest.mark.parametrize(
    "source",
    [
        "",
        "   ",
    ],
)
def test_document_metadata_rejects_empty_source(source: str) -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            source=source,
        )


def test_document_metadata_rejects_empty_error_message() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            error_message="   ",
        )


def test_document_metadata_rejects_naive_processed_at() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            processed_at=datetime(2026, 11, 2, 12, 0, 0),
        )


def test_document_metadata_accepts_pending_status() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        status=DocumentStatus.PENDING,
    )
    assert document.processed_at is None
    assert document.error_message is None


def test_document_metadata_accepts_processing_status() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        status=DocumentStatus.PROCESSING,
    )
    assert document.processed_at is None
    assert document.error_message is None


def test_document_metadata_accepts_completed_status() -> None:
    processed_at = datetime.now(UTC)
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        status=DocumentStatus.COMPLETED,
        processed_at=processed_at,
    )
    assert document.processed_at == processed_at


def test_document_metadata_rejects_completed_without_timestamp() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            status=DocumentStatus.COMPLETED,
        )


def test_document_metadata_accepts_failed_status() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        status=DocumentStatus.FAILED,
        error_message="PDF parsing failed",
    )
    assert document.error_message == "PDF parsing failed"


def test_document_metadata_rejects_failed_without_error() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            status=DocumentStatus.FAILED,
        )


def test_document_metadata_rejects_error_for_completed_status() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            organization_id=uuid4(),
            filename="report.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=100,
            status=DocumentStatus.COMPLETED,
            processed_at=datetime.now(UTC),
            error_message="Unexpected error",
        )
