"""Tests for the document deletion service."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from nexus_ai.exceptions import DocumentProcessingError
from nexus_ai.models import (
    DocumentDeletionStatus,
    DocumentMetadata,
)
from nexus_ai.services.document_deletion import DocumentDeletionService


class FakeDocumentRepository:
    """In-memory repository for deletion tests."""

    def __init__(self) -> None:
        self.documents: dict[UUID, DocumentMetadata] = {}
        self.should_fail_delete = False
        self.should_fail_mark_failed = False
        self.claims: dict[UUID, tuple[UUID, datetime]] = {}

    def get_by_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> DocumentMetadata | None:
        document = self.documents.get(document_id)

        if document is None or document.organization_id != organization_id:
            return None

        return document

    def claim_deletion(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
    ) -> bool:
        document = self.get_by_id(organization_id, document_id)

        if document is None:
            return False

        existing = self.claims.get(document_id)
        if existing is not None and existing[1] > claimed_at:
            return False

        self.claims[document_id] = (claim_token, expires_at)
        return True

    def claim_pending_deletions(
        self,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
        limit: int,
    ) -> list[DocumentMetadata]:
        return []

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        document = self.get_by_id(organization_id, document_id)
        existing = self.claims.get(document_id)

        if document is None or existing is None:
            return False

        if existing[0] != claim_token or existing[1] <= datetime.now(UTC):
            return False

        if self.should_fail_delete:
            raise RuntimeError("Database unavailable")

        del self.documents[document_id]
        del self.claims[document_id]
        return True

    def mark_deletion_failed_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        error_message: str,
    ) -> bool:
        document = self.get_by_id(organization_id, document_id)
        existing = self.claims.get(document_id)

        if document is None or existing is None or existing[0] != claim_token:
            return False

        if self.should_fail_mark_failed:
            raise RuntimeError("Database unavailable")

        updated = DocumentMetadata.model_validate(
            document.model_dump()
            | {
                "deletion_status": DocumentDeletionStatus.FAILED,
                "deletion_error": error_message,
                "deletion_requested_at": (
                    document.deletion_requested_at or datetime.now(UTC)
                ),
            }
        )
        self.documents[document_id] = updated
        del self.claims[document_id]
        return True

    def mark_deletion_pending(
        self,
        organization_id: UUID,
        document_id: UUID,
        requested_at: datetime,
    ) -> DocumentMetadata | None:
        document = self.get_by_id(organization_id, document_id)

        if document is None:
            return None

        updated = DocumentMetadata.model_validate(
            document.model_dump()
            | {
                "deletion_status": DocumentDeletionStatus.PENDING,
                "deletion_error": None,
                "deletion_requested_at": requested_at,
            }
        )
        self.documents[document_id] = updated
        return updated

    def mark_deletion_failed(
        self,
        organization_id: UUID,
        document_id: UUID,
        error_message: str,
    ) -> DocumentMetadata | None:
        if self.should_fail_mark_failed:
            raise RuntimeError("Database unavailable")

        document = self.get_by_id(organization_id, document_id)

        if document is None:
            return None

        updated = DocumentMetadata.model_validate(
            document.model_dump()
            | {
                "deletion_status": DocumentDeletionStatus.FAILED,
                "deletion_error": error_message,
                "deletion_requested_at": (
                    document.deletion_requested_at or datetime.now(UTC)
                ),
            }
        )
        self.documents[document_id] = updated
        return updated

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        if self.should_fail_delete:
            raise RuntimeError("Database unavailable")

        document = self.get_by_id(organization_id, document_id)

        if document is None:
            return False

        del self.documents[document_id]
        return True


class FakeDocumentStorage:
    """In-memory storage for deletion tests."""

    def __init__(self) -> None:
        self.documents: dict[UUID, Path] = {}
        self.deleted_ids: list[UUID] = []
        self.should_fail_delete = False

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        if self.should_fail_delete:
            raise RuntimeError("Storage unavailable")

        self.deleted_ids.append(document_id)
        return self.documents.pop(document_id, None) is not None


@pytest.fixture
def dependencies(
    tmp_path: Path,
) -> tuple[FakeDocumentRepository, FakeDocumentStorage, UUID, UUID]:
    """Create a document and its fake dependencies."""
    organization_id = uuid4()
    document = DocumentMetadata(
        organization_id=organization_id,
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )

    repository = FakeDocumentRepository()
    repository.documents[document.document_id] = document

    storage = FakeDocumentStorage()
    storage.documents[document.document_id] = tmp_path / "report.pdf"

    return repository, storage, organization_id, document.document_id


def test_successful_document_deletion(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, organization_id, document_id = dependencies
    service = DocumentDeletionService(repository, storage)

    result = service.delete(organization_id, document_id)

    assert result is True
    assert document_id not in repository.documents
    assert document_id not in storage.documents
    assert document_id in storage.deleted_ids


def test_delete_returns_false_when_document_does_not_exist() -> None:
    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    service = DocumentDeletionService(repository, storage)

    result = service.delete(uuid4(), uuid4())

    assert result is False
    assert storage.deleted_ids == []


def test_delete_does_not_delete_another_organizations_document(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, _, document_id = dependencies
    service = DocumentDeletionService(repository, storage)

    result = service.delete(uuid4(), document_id)

    assert result is False
    assert document_id in repository.documents
    assert document_id in storage.documents
    assert storage.deleted_ids == []


def test_storage_failure_preserves_document_metadata(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, organization_id, document_id = dependencies
    storage.should_fail_delete = True
    service = DocumentDeletionService(repository, storage)

    with pytest.raises(DocumentProcessingError):
        service.delete(organization_id, document_id)

    assert document_id in repository.documents
    assert document_id in storage.documents
    assert storage.deleted_ids == []


def test_repository_failure_preserves_document_metadata(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, organization_id, document_id = dependencies
    repository.should_fail_delete = True
    service = DocumentDeletionService(repository, storage)

    with pytest.raises(DocumentProcessingError):
        service.delete(organization_id, document_id)

    assert document_id in repository.documents
    assert document_id not in storage.documents
    assert document_id in storage.deleted_ids


def test_retry_deletes_document_when_file_is_already_missing(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, organization_id, document_id = dependencies
    storage.documents.pop(document_id)

    service = DocumentDeletionService(repository, storage)

    result = service.delete(organization_id, document_id)

    assert result is True
    assert document_id not in repository.documents


def test_expired_claim_cannot_delete_document_metadata(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, storage, organization_id, document_id = dependencies

    expired_token = uuid4()
    repository.claims[document_id] = (
        expired_token,
        datetime.now(UTC),
    )

    result = repository.delete_claimed(
        organization_id,
        document_id,
        claim_token=expired_token,
    )

    assert result is False
    assert document_id in repository.documents
    assert document_id in storage.documents


def test_stale_worker_cannot_mark_new_claim_as_failed(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
) -> None:
    repository, _, organization_id, document_id = dependencies

    old_token = uuid4()
    new_token = uuid4()

    repository.claims[document_id] = (
        new_token,
        datetime.now(UTC).replace(microsecond=0),
    )

    result = repository.mark_deletion_failed_claimed(
        organization_id,
        document_id,
        claim_token=old_token,
        error_message="Old worker failed.",
    )

    assert result is False
    assert repository.claims[document_id][0] == new_token
    assert (
        repository.documents[document_id].deletion_status
        == DocumentDeletionStatus.NOT_REQUESTED
    )
