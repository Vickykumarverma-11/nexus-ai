"""SQLAlchemy implementation of the document repository."""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.models.document import DocumentModel
from nexus_ai.exceptions import DocumentConflictError
from nexus_ai.models import (
    DocumentDeletionStatus,
    DocumentMetadata,
    utc_now,
)


class SQLAlchemyDocumentRepository:
    """Persist and retrieve document metadata using SQLAlchemy."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        """Initialize the repository with a session factory."""
        self._session_factory = session_factory

    def find_by_checksum(
        self,
        organization_id: UUID,
        checksum_sha256: str,
    ) -> DocumentMetadata | None:
        """Find a document by checksum within an organization."""
        statement = select(DocumentModel).where(
            DocumentModel.organization_id == organization_id,
            DocumentModel.checksum_sha256 == checksum_sha256,
        )

        with self._session_factory() as session:
            record = session.scalar(statement)
            return self._to_domain(record) if record is not None else None

    def get_by_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> DocumentMetadata | None:
        """Retrieve a document belonging to the specified organization."""
        statement = select(DocumentModel).where(
            DocumentModel.organization_id == organization_id,
            DocumentModel.document_id == document_id,
        )

        with self._session_factory() as session:
            record = session.scalar(statement)
            return self._to_domain(record) if record is not None else None

    def list_by_organization(
        self,
        organization_id: UUID,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[DocumentMetadata], int]:
        """Return a page of documents belonging to one organization."""
        filters = DocumentModel.organization_id == organization_id

        count_statement = select(func.count()).select_from(DocumentModel).where(filters)

        records_statement = (
            select(DocumentModel)
            .where(filters)
            .order_by(
                DocumentModel.created_at.desc(),
                DocumentModel.document_id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        with self._session_factory() as session:
            total_items = session.scalar(count_statement) or 0
            records = session.scalars(records_statement).all()

            documents = [self._to_domain(record) for record in records]

        return documents, total_items

    def save(self, document: DocumentMetadata) -> DocumentMetadata:
        """Insert or update a document and return its persisted state."""
        try:
            with self._session_factory() as session:
                with session.begin():
                    record = session.get(DocumentModel, document.document_id)

                    if record is None:
                        record = DocumentModel(
                            document_id=document.document_id,
                            organization_id=document.organization_id,
                            filename=document.filename,
                            extension=document.extension,
                            mime_type=document.mime_type,
                            size_bytes=document.size_bytes,
                            status=document.status.value,
                            source=document.source,
                            checksum_sha256=document.checksum_sha256,
                            metadata_json=document.metadata,
                            error_message=document.error_message,
                            processed_at=document.processed_at,
                            created_at=document.created_at,
                            updated_at=document.updated_at,
                            deletion_status=document.deletion_status.value,
                            deletion_error=document.deletion_error,
                            deletion_requested_at=document.deletion_requested_at,
                        )
                        session.add(record)
                    else:
                        if record.organization_id != document.organization_id:
                            raise ValueError(
                                "Document ID already belongs to another organization."
                            )

                        record.filename = document.filename
                        record.extension = document.extension
                        record.mime_type = document.mime_type
                        record.size_bytes = document.size_bytes
                        record.status = document.status.value
                        record.source = document.source
                        record.checksum_sha256 = document.checksum_sha256
                        record.metadata_json = document.metadata
                        record.error_message = document.error_message
                        record.processed_at = document.processed_at
                        record.deletion_status = document.deletion_status.value
                        record.deletion_error = document.deletion_error
                        record.deletion_requested_at = document.deletion_requested_at
                        record.updated_at = utc_now()

                    session.flush()
                    session.refresh(record)
                    result = self._to_domain(record)

                return result

        except IntegrityError as exc:
            if self._is_checksum_conflict(exc):
                raise DocumentConflictError(
                    "A document with identical content already exists "
                    "in this organization."
                ) from exc

            raise

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Delete a document only when it belongs to the organization."""
        statement = select(DocumentModel).where(
            DocumentModel.organization_id == organization_id,
            DocumentModel.document_id == document_id,
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return False

                session.delete(record)

            return True

    def mark_deletion_pending(
        self,
        organization_id: UUID,
        document_id: UUID,
        requested_at: datetime,
    ) -> DocumentMetadata | None:
        """Mark a document as pending deletion."""
        if requested_at.tzinfo is None or requested_at.utcoffset() is None:
            raise ValueError("requested_at must be timezone-aware")

        statement = select(DocumentModel).where(
            DocumentModel.organization_id == organization_id,
            DocumentModel.document_id == document_id,
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return None

                if record.deletion_requested_at is None:
                    record.deletion_requested_at = requested_at

                record.deletion_status = DocumentDeletionStatus.PENDING.value
                record.deletion_error = None
                record.updated_at = utc_now()

                session.flush()
                session.refresh(record)
                result = self._to_domain(record)

            return result

    def mark_deletion_failed(
        self,
        organization_id: UUID,
        document_id: UUID,
        error_message: str,
    ) -> DocumentMetadata | None:
        """Record a failed deletion attempt."""
        normalized_error = error_message.strip()[:2000]

        if not normalized_error:
            raise ValueError("error_message cannot be empty")

        statement = select(DocumentModel).where(
            DocumentModel.organization_id == organization_id,
            DocumentModel.document_id == document_id,
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return None

                if record.deletion_requested_at is None:
                    record.deletion_requested_at = utc_now()

                record.deletion_status = DocumentDeletionStatus.FAILED.value
                record.deletion_error = normalized_error
                record.updated_at = utc_now()

                session.flush()
                session.refresh(record)
                result = self._to_domain(record)

            return result

    def claim_deletion(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
    ) -> bool:
        """Atomically claim one document for deletion."""
        if claimed_at.tzinfo is None or claimed_at.utcoffset() is None:
            raise ValueError("claimed_at must be timezone-aware")

        if expires_at.tzinfo is None or expires_at.utcoffset() is None:
            raise ValueError("expires_at must be timezone-aware")

        if expires_at <= claimed_at:
            raise ValueError("expires_at must be later than claimed_at")

        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.organization_id == organization_id,
                DocumentModel.document_id == document_id,
                (
                    DocumentModel.deletion_claim_token.is_(None)
                    | (DocumentModel.deletion_claim_expires_at <= claimed_at)
                ),
            )
            .with_for_update(skip_locked=True)
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return False

                if record.deletion_requested_at is None:
                    record.deletion_requested_at = claimed_at

                record.deletion_status = DocumentDeletionStatus.PENDING.value
                record.deletion_error = None
                record.deletion_claim_token = claim_token
                record.deletion_claim_expires_at = expires_at
                record.updated_at = claimed_at

            return True

    def claim_pending_deletions(
        self,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
        limit: int,
    ) -> list[DocumentMetadata]:
        """Atomically claim a batch of pending and failed deletions."""
        if limit < 1:
            raise ValueError("limit must be at least 1")

        if claimed_at.tzinfo is None or claimed_at.utcoffset() is None:
            raise ValueError("claimed_at must be timezone-aware")

        if expires_at.tzinfo is None or expires_at.utcoffset() is None:
            raise ValueError("expires_at must be timezone-aware")

        if expires_at <= claimed_at:
            raise ValueError("expires_at must be later than claimed_at")

        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.deletion_status.in_(
                    [
                        DocumentDeletionStatus.PENDING.value,
                        DocumentDeletionStatus.FAILED.value,
                    ]
                ),
                (
                    DocumentModel.deletion_claim_token.is_(None)
                    | (DocumentModel.deletion_claim_expires_at <= claimed_at)
                ),
            )
            .order_by(
                DocumentModel.deletion_requested_at.asc(),
                DocumentModel.document_id.asc(),
            )
            .limit(limit)
            .with_for_update(skip_locked=True)
        )

        with self._session_factory() as session:
            with session.begin():
                records = session.scalars(statement).all()

                for record in records:
                    record.deletion_claim_token = claim_token
                    record.deletion_claim_expires_at = expires_at
                    record.updated_at = claimed_at

                session.flush()

                documents = [self._to_domain(record) for record in records]

            return documents

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        """Delete metadata only when the claim is still valid."""
        now = utc_now()

        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.organization_id == organization_id,
                DocumentModel.document_id == document_id,
                DocumentModel.deletion_claim_token == claim_token,
                DocumentModel.deletion_claim_expires_at > now,
            )
            .with_for_update()
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return False

                session.delete(record)

            return True

    def mark_deletion_failed_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        error_message: str,
    ) -> bool:
        """Record a failure only when this worker still owns the claim."""
        normalized_error = error_message.strip()[:2000]

        if not normalized_error:
            raise ValueError("error_message cannot be empty")

        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.organization_id == organization_id,
                DocumentModel.document_id == document_id,
                DocumentModel.deletion_claim_token == claim_token,
            )
            .with_for_update()
        )

        with self._session_factory() as session:
            with session.begin():
                record = session.scalar(statement)

                if record is None:
                    return False

                if record.deletion_requested_at is None:
                    record.deletion_requested_at = utc_now()

                record.deletion_status = DocumentDeletionStatus.FAILED.value
                record.deletion_error = normalized_error
                record.deletion_claim_token = None
                record.deletion_claim_expires_at = None
                record.updated_at = utc_now()

            return True

    def list_pending_deletions(
        self,
        *,
        limit: int,
    ) -> list[DocumentMetadata]:
        """List pending and failed deletions for recovery."""
        if limit < 1:
            raise ValueError("limit must be at least 1")

        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.deletion_status.in_(
                    [
                        DocumentDeletionStatus.PENDING.value,
                        DocumentDeletionStatus.FAILED.value,
                    ]
                )
            )
            .order_by(
                DocumentModel.deletion_requested_at.asc(),
                DocumentModel.document_id.asc(),
            )
            .limit(limit)
        )

        with self._session_factory() as session:
            records = session.scalars(statement).all()
            return [self._to_domain(record) for record in records]

    @staticmethod
    def _to_domain(record: DocumentModel) -> DocumentMetadata:
        """Convert a database record into a validated domain model."""
        processed_at = record.processed_at

        # SQLite does not preserve timezone information for DateTime columns.
        if processed_at is not None and processed_at.tzinfo is None:
            processed_at = processed_at.replace(tzinfo=UTC)

        created_at = record.created_at
        updated_at = record.updated_at

        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)

        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=UTC)

        return DocumentMetadata(
            document_id=record.document_id,
            organization_id=record.organization_id,
            filename=record.filename,
            extension=record.extension,
            mime_type=record.mime_type,
            size_bytes=record.size_bytes,
            status=record.status,
            source=record.source,
            checksum_sha256=record.checksum_sha256,
            metadata=record.metadata_json or {},
            error_message=record.error_message,
            processed_at=processed_at,
            created_at=created_at,
            updated_at=updated_at,
            deletion_status=record.deletion_status,
            deletion_error=record.deletion_error,
            deletion_requested_at=(
                record.deletion_requested_at.replace(tzinfo=UTC)
                if record.deletion_requested_at is not None
                and record.deletion_requested_at.tzinfo is None
                else record.deletion_requested_at
            ),
        )

    @staticmethod
    def _is_checksum_conflict(error: IntegrityError) -> bool:
        """Identify the organization-scoped checksum unique constraint."""
        original_error = error.orig

        diagnostic = getattr(original_error, "diag", None)
        constraint_name = getattr(diagnostic, "constraint_name", None)

        if constraint_name == "uq_documents_organization_checksum":
            return True

        return (
            "UNIQUE constraint failed: "
            "documents.organization_id, documents.checksum_sha256"
        ) in str(original_error)
