"""Background worker for recovering incomplete document deletions."""

import asyncio
import logging

from nexus_ai.services.document_deletion_recovery import (
    DocumentDeletionRecoveryService,
)

logger = logging.getLogger(__name__)


class DocumentDeletionRecoveryWorker:
    """Run document deletion recovery periodically."""

    def __init__(
        self,
        recovery_service: DocumentDeletionRecoveryService,
        *,
        interval_seconds: int = 60,
        batch_size: int = 100,
    ) -> None:
        if interval_seconds < 5:
            raise ValueError("Recovery interval must be at least 5 seconds.")

        if batch_size < 1:
            raise ValueError("Recovery batch size must be positive.")

        self._recovery_service = recovery_service
        self._interval_seconds = interval_seconds
        self._batch_size = batch_size
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the worker if it is not already running."""
        if self._task is not None and not self._task.done():
            return

        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._run(self._stop_event),
            name="document-deletion-recovery",
        )

        logger.info("Document deletion recovery worker started")

    async def stop(self) -> None:
        """Stop the worker and wait for the active batch to finish."""
        if self._task is None:
            return

        if self._stop_event is not None:
            self._stop_event.set()

        try:
            await self._task
        finally:
            self._task = None
            self._stop_event = None

        logger.info("Document deletion recovery worker stopped")

    async def _run(self, stop_event: asyncio.Event) -> None:
        """Execute recovery batches until shutdown is requested."""
        while not stop_event.is_set():
            try:
                result = await asyncio.to_thread(
                    self._recovery_service.recover,
                    limit=self._batch_size,
                )

                if result.attempted:
                    logger.info(
                        "Document deletion recovery completed: "
                        "attempted=%s deleted=%s failed=%s skipped=%s",
                        result.attempted,
                        result.deleted,
                        result.failed,
                        result.skipped,
                    )

            except Exception:
                logger.exception("Document deletion recovery batch failed")

            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._interval_seconds,
                )
            except TimeoutError:
                continue
