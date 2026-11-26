"""Tests for the SQLAlchemy document repository."""

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.base import Base
from nexus_ai.db.repositories.document_repository import (
    SQLAlchemyDocumentRepository,
)
from nexus_ai.exceptions import DocumentConflictError
from nexus_ai.models import (
    DocumentDeletionStatus,
    DocumentMetadata,
    DocumentStatus,
)


@pytest.fixture
def repository() -> Generator[SQLAlchemyDocumentRepository]:
    """Create a repository backed by an isolated in-memory database."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    session_factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        yield SQLAlchemyDocumentRepository(session_factory)
    finally:
        engine.dispose()


def create_document(
    *,
    organization_id=None,
    status: DocumentStatus = DocumentStatus.PENDING,
    processed_at: datetime | None = None,
    error_message: str | None = None,
) -> DocumentMetadata:
    """Create valid document metadata for repository tests."""
    return DocumentMetadata(
        organization_id=organization_id or uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
        checksum_sha256="a" * 64,
        status=status,
        processed_at=processed_at,
        error_message=error_message,
        metadata={"category": "reports", "year": 2026},
    )


def test_save_and_get_document(repository: SQLAlchemyDocumentRepository) -> None:
    document = create_document()

    saved = repository.save(document)
    retrieved = repository.get_by_id(
        document.organization_id,
        document.document_id,
    )

    assert saved.document_id == document.document_id
    assert retrieved is not None
    assert retrieved.document_id == document.document_id
    assert retrieved.organization_id == document.organization_id
    assert retrieved.filename == document.filename
    assert retrieved.metadata == document.metadata


def test_find_by_checksum_within_organization(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    found = repository.find_by_checksum(
        document.organization_id,
        document.checksum_sha256,
    )

    assert found is not None
    assert found.document_id == document.document_id


def test_checksum_lookup_does_not_cross_organizations(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    result = repository.find_by_checksum(
        uuid4(),
        document.checksum_sha256,
    )

    assert result is None


def test_get_by_id_does_not_cross_organizations(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    result = repository.get_by_id(
        uuid4(),
        document.document_id,
    )

    assert result is None


def test_save_updates_existing_document(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    completed_at = datetime.now(UTC)
    completed = document.model_copy(
        update={
            "status": DocumentStatus.COMPLETED,
            "processed_at": completed_at,
            "updated_at": datetime.now(UTC),
        }
    )

    saved = repository.save(completed)
    retrieved = repository.get_by_id(
        document.organization_id,
        document.document_id,
    )

    assert retrieved is not None
    assert saved.status == DocumentStatus.COMPLETED
    assert retrieved.status == DocumentStatus.COMPLETED
    assert retrieved.processed_at is not None
    assert retrieved.error_message is None


def test_save_rejects_document_id_from_another_organization(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    conflicting_document = document.model_copy(
        update={
            "organization_id": uuid4(),
            "filename": "another.pdf",
        }
    )

    with pytest.raises(ValueError, match="another organization"):
        repository.save(conflicting_document)


def test_delete_document(repository: SQLAlchemyDocumentRepository) -> None:
    document = create_document()
    repository.save(document)

    deleted = repository.delete(
        document.organization_id,
        document.document_id,
    )

    assert deleted is True
    assert (
        repository.get_by_id(
            document.organization_id,
            document.document_id,
        )
        is None
    )


def test_delete_does_not_cross_organizations(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    deleted = repository.delete(
        uuid4(),
        document.document_id,
    )

    assert deleted is False
    assert (
        repository.get_by_id(
            document.organization_id,
            document.document_id,
        )
        is not None
    )


def test_delete_returns_false_for_missing_document(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    assert repository.delete(uuid4(), uuid4()) is False


def test_multiple_organizations_can_have_same_checksum(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    checksum = "b" * 64

    first = create_document(organization_id=uuid4()).model_copy(
        update={"checksum_sha256": checksum}
    )
    second = create_document(organization_id=uuid4()).model_copy(
        update={"checksum_sha256": checksum}
    )

    repository.save(first)
    repository.save(second)

    assert (
        repository.find_by_checksum(
            first.organization_id,
            checksum,
        )
        is not None
    )

    assert (
        repository.find_by_checksum(
            second.organization_id,
            checksum,
        )
        is not None
    )


def test_save_rejects_duplicate_checksum_within_organization(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    organization_id = uuid4()

    first = create_document(
        organization_id=organization_id,
    )
    second = create_document(
        organization_id=organization_id,
    ).model_copy(
        update={
            "document_id": uuid4(),
            "filename": "duplicate.pdf",
        }
    )

    repository.save(first)

    with pytest.raises(
        DocumentConflictError,
        match="identical content already exists",
    ):
        repository.save(second)

    retrieved = repository.get_by_id(
        organization_id,
        first.document_id,
    )

    assert retrieved is not None
    assert (
        repository.get_by_id(
            organization_id,
            second.document_id,
        )
        is None
    )


def test_list_by_organization_returns_paginated_documents(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    organization_id = uuid4()
    base_time = datetime.now(UTC)

    documents = [
        create_document(organization_id=organization_id).model_copy(
            update={
                "checksum_sha256": f"{index:064x}",
                "created_at": base_time + timedelta(minutes=index),
            }
        )
        for index in range(3)
    ]

    for document in documents:
        repository.save(document)

    page, total_items = repository.list_by_organization(
        organization_id,
        offset=0,
        limit=2,
    )

    assert total_items == 3
    assert len(page) == 2
    assert page[0].document_id == documents[2].document_id
    assert page[1].document_id == documents[1].document_id


def test_list_by_organization_does_not_return_other_tenants(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    organization_id = uuid4()

    own_document = create_document(organization_id=organization_id)
    other_document = create_document()

    repository.save(own_document)
    repository.save(other_document)

    documents, total_items = repository.list_by_organization(
        organization_id,
        offset=0,
        limit=20,
    )

    assert total_items == 1
    assert len(documents) == 1
    assert documents[0].document_id == own_document.document_id


def test_list_by_organization_returns_empty_page(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    documents, total_items = repository.list_by_organization(
        uuid4(),
        offset=0,
        limit=20,
    )

    assert documents == []
    assert total_items == 0


def test_list_by_organization_applies_offset(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    organization_id = uuid4()
    base_time = datetime.now(UTC)

    documents = [
        create_document(organization_id=organization_id).model_copy(
            update={
                "checksum_sha256": f"{index:064x}",
                "created_at": base_time + timedelta(minutes=index),
            }
        )
        for index in range(3)
    ]

    for document in documents:
        repository.save(document)

    page, total_items = repository.list_by_organization(
        organization_id,
        offset=1,
        limit=1,
    )

    assert total_items == 3
    assert len(page) == 1
    assert page[0].document_id == documents[1].document_id


def test_mark_deletion_pending(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)
    requested_at = datetime.now(UTC)

    result = repository.mark_deletion_pending(
        document.organization_id,
        document.document_id,
        requested_at,
    )

    assert result is not None
    assert result.deletion_status == DocumentDeletionStatus.PENDING
    assert result.deletion_error is None
    assert result.deletion_requested_at is not None


def test_mark_deletion_pending_does_not_cross_organizations(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)

    result = repository.mark_deletion_pending(
        uuid4(),
        document.document_id,
        datetime.now(UTC),
    )

    assert result is None


def test_mark_deletion_failed_preserves_request_timestamp(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    document = create_document()
    repository.save(document)
    requested_at = datetime.now(UTC)

    repository.mark_deletion_pending(
        document.organization_id,
        document.document_id,
        requested_at,
    )

    result = repository.mark_deletion_failed(
        document.organization_id,
        document.document_id,
        "Storage cleanup failed.",
    )

    assert result is not None
    assert result.deletion_status == DocumentDeletionStatus.FAILED
    assert result.deletion_error == "Storage cleanup failed."
    assert result.deletion_requested_at == requested_at


def test_list_pending_deletions_returns_pending_and_failed(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    pending = create_document()
    failed = create_document()
    untouched = create_document()

    repository.save(pending)
    repository.save(failed)
    repository.save(untouched)

    repository.mark_deletion_pending(
        pending.organization_id,
        pending.document_id,
        datetime.now(UTC),
    )

    repository.mark_deletion_pending(
        failed.organization_id,
        failed.document_id,
        datetime.now(UTC),
    )

    repository.mark_deletion_failed(
        failed.organization_id,
        failed.document_id,
        "Previous cleanup failed.",
    )

    results = repository.list_pending_deletions(limit=10)

    result_ids = {document.document_id for document in results}

    assert result_ids == {pending.document_id, failed.document_id}
    assert untouched.document_id not in result_ids


def test_list_pending_deletions_respects_limit(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    documents = [create_document() for _ in range(3)]

    for document in documents:
        repository.save(document)
        repository.mark_deletion_pending(
            document.organization_id,
            document.document_id,
            datetime.now(UTC),
        )

    results = repository.list_pending_deletions(limit=2)

    assert len(results) == 2


def test_list_pending_deletions_rejects_invalid_limit(
    repository: SQLAlchemyDocumentRepository,
) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        repository.list_pending_deletions(limit=0)
