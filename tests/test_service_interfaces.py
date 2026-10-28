"""Tests for typed service interfaces."""

from pathlib import Path
from uuid import uuid4

from nexus_ai.models import DocumentMetadata


class FakeDocumentStorage:
    """In-memory implementation for testing the storage contract."""

    def __init__(self) -> None:
        self.documents: dict[str, Path] = {}

    def save(self, source: Path, document: DocumentMetadata) -> Path:
        stored_path = Path("/fake-storage") / document.filename
        self.documents[str(document.document_id)] = stored_path
        return stored_path

    def get_path(self, document_id: object) -> Path | None:
        return self.documents.get(str(document_id))

    def delete(self, document_id: object) -> bool:
        return self.documents.pop(str(document_id), None) is not None


def test_fake_storage_implements_document_storage_protocol() -> None:
    storage = FakeDocumentStorage()

    assert callable(storage.save)
    assert callable(storage.get_path)
    assert callable(storage.delete)


def test_fake_storage_saves_and_retrieves_document() -> None:
    storage = FakeDocumentStorage()
    document = DocumentMetadata(
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )

    stored_path = storage.save(Path("/uploads/report.pdf"), document)

    assert stored_path == Path("/fake-storage/report.pdf")
    assert storage.get_path(document.document_id) == stored_path


def test_fake_storage_delete_returns_expected_result() -> None:
    storage = FakeDocumentStorage()
    document_id = uuid4()
    storage.documents[str(document_id)] = Path("/fake-storage/report.pdf")

    assert storage.delete(document_id) is True
    assert storage.delete(document_id) is False
