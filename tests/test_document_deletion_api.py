"""Integration tests for document deletion endpoints."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from nexus_ai.models import DocumentDeletionStatus, DocumentMetadata


class FakeDocumentRepository:
    """In-memory tenant-scoped repository."""

    def __init__(self) -> None:
        self.claims: dict[UUID, tuple[UUID, datetime]] = {}
        self.documents: dict[UUID, DocumentMetadata] = {}
        self.should_fail_delete = False
        self.should_fail_mark_failed = False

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
                "deletion_requested_at": (
                    document.deletion_requested_at or requested_at
                ),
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
    """In-memory document storage."""

    def __init__(self) -> None:
        self.documents: dict[UUID, Path] = {}
        self.should_fail_delete = False

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        if self.should_fail_delete:
            raise RuntimeError("Storage unavailable")

        return self.documents.pop(document_id, None) is not None


@pytest.fixture
def dependencies(
    tmp_path: Path,
) -> tuple[FakeDocumentRepository, FakeDocumentStorage, UUID, UUID]:
    """Create an isolated document and its dependencies."""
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


@pytest.fixture
def client(
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    create_test_client,
) -> TestClient:
    """Create a test client with injected dependencies."""
    repository, storage, _, _ = dependencies

    with create_test_client(
        document_repository=repository,
        document_storage=storage,
    ) as test_client:
        yield test_client


def test_delete_document_returns_204(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    repository, storage, organization_id, document_id = dependencies

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 204
    assert response.content == b""
    assert document_id not in repository.documents
    assert document_id not in storage.documents


def test_delete_document_returns_409_when_deletion_is_in_progress(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    repository, storage, organization_id, document_id = dependencies

    repository.claims[document_id] = (
        uuid4(),
        datetime.now(UTC) + timedelta(minutes=5),
    )

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 409
    assert response.json()["detail"] == ("Document deletion is already in progress.")
    assert document_id in repository.documents
    assert document_id in storage.documents


def test_delete_document_returns_404_when_missing(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    _, _, organization_id, _ = dependencies

    response = client.delete(
        f"/api/v1/documents/{uuid4()}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_delete_document_prevents_cross_tenant_access(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    repository, storage, _, document_id = dependencies

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=make_auth_headers(),
    )

    assert response.status_code == 404
    assert document_id in repository.documents
    assert document_id in storage.documents


def test_delete_document_returns_500_when_storage_fails(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    repository, storage, organization_id, document_id = dependencies
    storage.should_fail_delete = True

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 500
    assert document_id in repository.documents
    assert document_id in storage.documents


def test_delete_document_returns_500_when_database_fails(
    client: TestClient,
    dependencies: tuple[
        FakeDocumentRepository,
        FakeDocumentStorage,
        UUID,
        UUID,
    ],
    make_auth_headers,
) -> None:
    repository, storage, organization_id, document_id = dependencies
    repository.should_fail_delete = True

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 500
    assert document_id in repository.documents
    assert document_id not in storage.documents
