from types import SimpleNamespace
from unittest.mock import MagicMock, call
from uuid import uuid4

import pytest

from nexus_ai.services.document_deletion_recovery import (
    DocumentDeletionRecoveryResult,
    DocumentDeletionRecoveryService,
)


def make_document():
    return SimpleNamespace(
        organization_id=uuid4(),
        document_id=uuid4(),
    )


def test_recover_processes_successful_failed_and_skipped_documents():
    documents = [make_document(), make_document(), make_document()]

    repository = MagicMock()
    repository.claim_pending_deletions.return_value = documents

    deletion_service = MagicMock()
    deletion_service.delete_claimed.side_effect = [
        True,
        RuntimeError("Storage unavailable"),
        False,
    ]

    service = DocumentDeletionRecoveryService(
        repository=repository,
        deletion_service=deletion_service,
    )

    result = service.recover(limit=10)

    assert result == DocumentDeletionRecoveryResult(
        attempted=3,
        deleted=1,
        failed=1,
        skipped=1,
    )

    claim_call = repository.claim_pending_deletions.call_args
    assert claim_call.kwargs["limit"] == 10
    assert claim_call.kwargs["expires_at"] > claim_call.kwargs["claimed_at"]
    assert claim_call.kwargs["claim_token"] is not None

    claim_token = claim_call.kwargs["claim_token"]

    assert deletion_service.delete_claimed.call_args_list == [
        call(
            organization_id=document.organization_id,
            document_id=document.document_id,
            claim_token=claim_token,
        )
        for document in documents
    ]


def test_recover_returns_zero_counts_when_no_documents_are_claimed():
    repository = MagicMock()
    repository.claim_pending_deletions.return_value = []

    deletion_service = MagicMock()

    service = DocumentDeletionRecoveryService(
        repository=repository,
        deletion_service=deletion_service,
    )

    result = service.recover()

    assert result == DocumentDeletionRecoveryResult()
    deletion_service.delete_claimed.assert_not_called()
    repository.claim_pending_deletions.assert_called_once()


def test_recover_rejects_invalid_limit():
    repository = MagicMock()
    deletion_service = MagicMock()

    service = DocumentDeletionRecoveryService(
        repository=repository,
        deletion_service=deletion_service,
    )

    with pytest.raises(ValueError, match="greater than zero"):
        service.recover(limit=0)

    repository.claim_pending_deletions.assert_not_called()
    deletion_service.delete_claimed.assert_not_called()
