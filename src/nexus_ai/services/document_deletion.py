"""Coordinate safe document deletion across application storage."""

from contextlib import suppress
from datetime import timedelta
from uuid import UUID, uuid4

from nexus_ai.exceptions import (
    DocumentDeletionInProgressError,
    DocumentProcessingError,
)
from nexus_ai.models import utc_now
from nexus_ai.services.interfaces import DocumentRepository, DocumentStorage


class DocumentDeletionService:
    """Delete document files and metadata safely."""

    def __init__(
        self,
        repository: DocumentRepository,
        storage: DocumentStorage,
        *,
        claim_lease_seconds: int = 300,
    ) -> None:
        """Initialize deletion dependencies."""
        if claim_lease_seconds < 1:
            raise ValueError("claim_lease_seconds must be greater than zero")

        self._repository = repository
        self._storage = storage
        self._claim_lease_seconds = claim_lease_seconds

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Claim and delete a document.

        Returns False when the document cannot be claimed.
        """
        claimed_at = utc_now()
        claim_token = uuid4()

        claimed = self._repository.claim_deletion(
            organization_id=organization_id,
            document_id=document_id,
            claim_token=claim_token,
            claimed_at=claimed_at,
            expires_at=claimed_at + timedelta(seconds=self._claim_lease_seconds),
        )

        if not claimed:
            document = self._repository.get_by_id(
                organization_id=organization_id,
                document_id=document_id,
            )

            if document is None:
                return False

            raise DocumentDeletionInProgressError(
                "Document deletion is already in progress."
            )

        return self.delete_claimed(
            organization_id=organization_id,
            document_id=document_id,
            claim_token=claim_token,
        )

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        """Delete a document using an already acquired claim."""
        document = self._repository.get_by_id(
            organization_id=organization_id,
            document_id=document_id,
        )

        if document is None:
            return False

        try:
            # Missing files are acceptable, making retries idempotent.
            self._storage.delete(organization_id, document_id)
        except Exception as exc:
            self._record_failure(
                organization_id,
                document_id,
                claim_token,
                "Unable to delete the stored document.",
            )
            raise DocumentProcessingError(
                "Unable to delete the stored document."
            ) from exc

        try:
            deleted = self._repository.delete_claimed(
                organization_id=organization_id,
                document_id=document_id,
                claim_token=claim_token,
            )
        except Exception as exc:
            self._record_failure(
                organization_id,
                document_id,
                claim_token,
                "Document file was deleted, but metadata cleanup failed.",
            )
            raise DocumentProcessingError(
                "Document file was deleted, but metadata cleanup failed."
            ) from exc

        return deleted

    def _record_failure(
        self,
        organization_id: UUID,
        document_id: UUID,
        claim_token: UUID,
        error_message: str,
    ) -> None:
        """Persist a failure without modifying another worker's claim."""
        with suppress(Exception):
            self._repository.mark_deletion_failed_claimed(
                organization_id=organization_id,
                document_id=document_id,
                claim_token=claim_token,
                error_message=error_message,
            )
