"""Recover document deletions that were not completed successfully."""

from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

from nexus_ai.models import utc_now
from nexus_ai.services.document_deletion import DocumentDeletionService
from nexus_ai.services.interfaces import DocumentRepository


@dataclass(frozen=True, slots=True)
class DocumentDeletionRecoveryResult:
    """Summary of a document deletion recovery batch."""

    attempted: int = 0
    deleted: int = 0
    failed: int = 0
    skipped: int = 0


class DocumentDeletionRecoveryService:
    """Retry pending and failed document deletions using atomic claims."""

    def __init__(
        self,
        repository: DocumentRepository,
        deletion_service: DocumentDeletionService,
        *,
        claim_lease_seconds: int = 300,
    ) -> None:
        if claim_lease_seconds < 1:
            raise ValueError("Claim lease must be greater than zero.")

        self._repository = repository
        self._deletion_service = deletion_service
        self._claim_lease_seconds = claim_lease_seconds

    def recover(self, *, limit: int = 100) -> DocumentDeletionRecoveryResult:
        """Claim and process a batch of pending or failed deletions."""
        if limit < 1:
            raise ValueError("Recovery limit must be greater than zero.")

        claimed_at = utc_now()
        claim_token = uuid4()

        documents = self._repository.claim_pending_deletions(
            claim_token=claim_token,
            claimed_at=claimed_at,
            expires_at=claimed_at + timedelta(seconds=self._claim_lease_seconds),
            limit=limit,
        )

        attempted = 0
        deleted = 0
        failed = 0
        skipped = 0

        for document in documents:
            attempted += 1

            try:
                was_deleted = self._deletion_service.delete_claimed(
                    organization_id=document.organization_id,
                    document_id=document.document_id,
                    claim_token=claim_token,
                )
            except Exception:
                failed += 1
                continue

            if was_deleted:
                deleted += 1
            else:
                skipped += 1

        return DocumentDeletionRecoveryResult(
            attempted=attempted,
            deleted=deleted,
            failed=failed,
            skipped=skipped,
        )
