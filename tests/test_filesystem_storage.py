"""Tests for filesystem-backed document storage."""

from uuid import uuid4

import pytest

from nexus_ai.exceptions import DocumentStorageError
from nexus_ai.models import DocumentMetadata
from nexus_ai.services.filesystem_storage import FileSystemDocumentStorage


@pytest.fixture
def storage(tmp_path):
    """Provide an isolated filesystem storage instance."""
    return FileSystemDocumentStorage(tmp_path / "documents")


@pytest.fixture
def document():
    """Provide document metadata for storage tests."""
    return DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=12,
    )


def test_save_and_retrieve_document(storage, document, tmp_path):
    source = tmp_path / "upload.pdf"
    content = b"sample pdf data"
    source.write_bytes(content)

    stored_path = storage.save(source, document)

    assert stored_path.is_file()
    assert stored_path.read_bytes() == content
    assert stored_path.name == "report.pdf"

    retrieved_path = storage.get_path(
        document.organization_id,
        document.document_id,
    )

    assert retrieved_path == stored_path


def test_documents_are_isolated_by_organization(
    storage,
    document,
    tmp_path,
):
    source = tmp_path / "upload.pdf"
    source.write_bytes(b"sample pdf data")

    storage.save(source, document)

    another_organization_id = uuid4()

    assert (
        storage.get_path(
            another_organization_id,
            document.document_id,
        )
        is None
    )

    assert (
        storage.delete(
            another_organization_id,
            document.document_id,
        )
        is False
    )

    assert (
        storage.get_path(
            document.organization_id,
            document.document_id,
        )
        is not None
    )


def test_delete_removes_document(storage, document, tmp_path):
    source = tmp_path / "upload.pdf"
    source.write_bytes(b"sample pdf data")

    storage.save(source, document)

    assert (
        storage.delete(
            document.organization_id,
            document.document_id,
        )
        is True
    )

    assert (
        storage.get_path(
            document.organization_id,
            document.document_id,
        )
        is None
    )

    assert (
        storage.delete(
            document.organization_id,
            document.document_id,
        )
        is False
    )


def test_save_rejects_duplicate_document(storage, document, tmp_path):
    source = tmp_path / "upload.pdf"
    source.write_bytes(b"original content")

    storage.save(source, document)

    another_source = tmp_path / "another.pdf"
    another_source.write_bytes(b"different content")

    with pytest.raises(DocumentStorageError):
        storage.save(another_source, document)

    stored_path = storage.get_path(
        document.organization_id,
        document.document_id,
    )

    assert stored_path is not None
    assert stored_path.read_bytes() == b"original content"


def test_save_rejects_missing_source(storage, document, tmp_path):
    missing_source = tmp_path / "missing.pdf"

    with pytest.raises(DocumentStorageError):
        storage.save(missing_source, document)


def test_save_sanitizes_document_filename(storage, tmp_path):
    # Bypass model validation deliberately to test storage's
    # defense-in-depth against malformed legacy metadata.
    document = DocumentMetadata.model_construct(
        organization_id=uuid4(),
        document_id=uuid4(),
        filename="../unsafe report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=12,
    )

    source = tmp_path / "upload.pdf"
    source.write_bytes(b"sample pdf data")

    stored_path = storage.save(source, document)

    assert stored_path.name == "unsafe_report.pdf"
    assert stored_path.is_relative_to(tmp_path / "documents")


def test_storage_rejects_organization_directory_symlink(
    storage,
    document,
    tmp_path,
):
    storage_root = tmp_path / "documents"
    organization_directory = storage_root / str(document.organization_id)

    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()

    storage_root.mkdir(parents=True)
    organization_directory.symlink_to(outside_directory)

    source = tmp_path / "upload.pdf"
    source.write_bytes(b"sample pdf data")

    with pytest.raises(DocumentStorageError):
        storage.save(source, document)

    assert list(outside_directory.iterdir()) == []
