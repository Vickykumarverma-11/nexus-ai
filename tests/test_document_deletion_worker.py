import asyncio
from unittest.mock import MagicMock

from nexus_ai.services.document_deletion_recovery import (
    DocumentDeletionRecoveryResult,
)
from nexus_ai.services.document_deletion_worker import (
    DocumentDeletionRecoveryWorker,
)


def test_worker_runs_recovery_and_stops() -> None:
    async def scenario() -> None:
        recovery_service = MagicMock()
        recovery_service.recover.return_value = DocumentDeletionRecoveryResult(
            attempted=2,
            deleted=2,
        )

        worker = DocumentDeletionRecoveryWorker(
            recovery_service,
            interval_seconds=5,
            batch_size=10,
        )

        await worker.start()

        for _ in range(50):
            if recovery_service.recover.called:
                break
            await asyncio.sleep(0.01)

        await worker.stop()

        recovery_service.recover.assert_called_once_with(limit=10)

    asyncio.run(scenario())


def test_worker_start_is_idempotent() -> None:
    async def scenario() -> None:
        recovery_service = MagicMock()
        recovery_service.recover.return_value = DocumentDeletionRecoveryResult()

        worker = DocumentDeletionRecoveryWorker(
            recovery_service,
            interval_seconds=5,
        )

        await worker.start()
        first_task = worker._task

        await worker.start()

        assert worker._task is first_task

        await worker.stop()

    asyncio.run(scenario())


def test_worker_rejects_invalid_interval() -> None:
    recovery_service = MagicMock()

    try:
        DocumentDeletionRecoveryWorker(
            recovery_service,
            interval_seconds=2,
        )
    except ValueError as exc:
        assert "at least 5 seconds" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_worker_rejects_invalid_batch_size() -> None:
    recovery_service = MagicMock()

    try:
        DocumentDeletionRecoveryWorker(
            recovery_service,
            batch_size=0,
        )
    except ValueError as exc:
        assert "must be positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
