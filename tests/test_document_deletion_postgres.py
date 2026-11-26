"""PostgreSQL integration tests for distributed document deletion claims."""

import os
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.models.document import DocumentModel
from nexus_ai.db.repositories.document_repository import (
    SQLAlchemyDocumentRepository,
)


@pytest.fixture
def postgres_repository() -> Generator[SQLAlchemyDocumentRepository]:
    """Create a repository connected to the dedicated PostgreSQL test DB."""
    database_url = os.getenv("NEXUS_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("NEXUS_TEST_DATABASE_URL is not configured")

    engine = create_engine(database_url, pool_pre_ping=True)

    if engine.dialect.name != "postgresql":
        engine.dispose()
        pytest.fail("PostgreSQL integration tests require PostgreSQL")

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


def create_pending_document(
    session: Session,
    *,
    organization_id,
    requested_at: datetime,
) -> DocumentModel:
    """Insert a pending document eligible for deletion recovery."""
    document = DocumentModel(
        document_id=uuid4(),
        organization_id=organization_id,
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
        checksum_sha256=uuid4().hex * 2,
        metadata_json={"category": "integration-test"},
        deletion_status="pending",
        deletion_requested_at=requested_at,
    )
    session.add(document)
    session.flush()
    return document


def test_batch_claim_skips_rows_locked_by_another_worker(
    postgres_repository: SQLAlchemyDocumentRepository,
) -> None:
    """A worker must skip locked rows and claim other eligible documents."""
    repository = postgres_repository
    session_factory = repository._session_factory

    organization_id = uuid4()
    now = datetime.now(UTC)
    first_document_id = uuid4()
    second_document_id = uuid4()

    try:
        with session_factory() as setup_session, setup_session.begin():
            first = create_pending_document(
                setup_session,
                organization_id=organization_id,
                requested_at=now,
            )
            second = create_pending_document(
                setup_session,
                organization_id=organization_id,
                requested_at=now + timedelta(seconds=1),
            )
            first_document_id = first.document_id
            second_document_id = second.document_id

        claim_token = uuid4()

        # Worker A holds a row lock on the first document.
        with session_factory() as locking_session, locking_session.begin():
            locking_session.scalar(
                select(DocumentModel)
                .where(DocumentModel.document_id == first_document_id)
                .with_for_update()
            )

            # Worker B must skip the locked first row and claim the second.
            claimed_documents = repository.claim_pending_deletions(
                claim_token=claim_token,
                claimed_at=now + timedelta(seconds=2),
                expires_at=now + timedelta(minutes=5),
                limit=1,
            )

            assert len(claimed_documents) == 1
            assert claimed_documents[0].document_id == second_document_id

        # Once Worker A releases its lock, another worker can claim the first.
        next_claim_token = uuid4()

        claimed_after_release = repository.claim_pending_deletions(
            claim_token=next_claim_token,
            claimed_at=now + timedelta(seconds=3),
            expires_at=now + timedelta(minutes=5),
            limit=1,
        )

        assert len(claimed_after_release) == 1
        assert claimed_after_release[0].document_id == first_document_id

    finally:
        with session_factory() as cleanup_session, cleanup_session.begin():
            cleanup_session.execute(
                DocumentModel.__table__.delete().where(
                    DocumentModel.document_id.in_(
                        [first_document_id, second_document_id]
                    )
                )
            )


def test_concurrent_workers_claim_distinct_document_batches(
    postgres_repository: SQLAlchemyDocumentRepository,
) -> None:
    """Concurrent workers must never receive the same document."""
    repository = postgres_repository
    session_factory = repository._session_factory

    organization_id = uuid4()
    now = datetime.now(UTC)
    document_ids = []

    try:
        with session_factory() as setup_session, setup_session.begin():
            for index in range(6):
                document = create_pending_document(
                    setup_session,
                    organization_id=organization_id,
                    requested_at=now + timedelta(seconds=index),
                )
                document_ids.append(document.document_id)

        barrier = Barrier(2)

        def claim_batch() -> list:
            claim_token = uuid4()
            barrier.wait(timeout=10)

            return repository.claim_pending_deletions(
                claim_token=claim_token,
                claimed_at=now + timedelta(minutes=1),
                expires_at=now + timedelta(minutes=6),
                limit=3,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_future = executor.submit(claim_batch)
            second_future = executor.submit(claim_batch)

            first_batch = first_future.result(timeout=15)
            second_batch = second_future.result(timeout=15)

        first_ids = {document.document_id for document in first_batch}
        second_ids = {document.document_id for document in second_batch}

        assert len(first_ids) == 3
        assert len(second_ids) == 3
        assert first_ids.isdisjoint(second_ids)
        assert first_ids | second_ids == set(document_ids)

    finally:
        with session_factory() as cleanup_session, cleanup_session.begin():
            cleanup_session.execute(
                DocumentModel.__table__.delete().where(
                    DocumentModel.document_id.in_(document_ids)
                )
            )
