"""Application lifecycle management and resource cleanup."""

import logging
from collections.abc import Callable
from contextlib import ExitStack

logger = logging.getLogger(__name__)

CleanupCallback = Callable[[], None]


class ApplicationLifecycle:
    """Manage application startup and resource cleanup."""

    def __init__(self) -> None:
        self._cleanup_stack = ExitStack()
        self._started = False
        self._closed = False

    @property
    def is_started(self) -> bool:
        """Return whether the lifecycle has started."""
        return self._started

    @property
    def is_closed(self) -> bool:
        """Return whether the lifecycle has closed."""
        return self._closed

    def register_cleanup(self, callback: CleanupCallback) -> None:
        """Register a cleanup callback for application shutdown."""
        if self._closed:
            raise RuntimeError("Cannot register cleanup after shutdown")

        self._cleanup_stack.callback(callback)

    def start(self) -> None:
        """Mark the application lifecycle as started."""
        if self._closed:
            raise RuntimeError("Cannot start a closed application")

        if self._started:
            return

        self._started = True
        logger.info("Application lifecycle started")

    def close(self) -> None:
        """Release registered resources exactly once."""
        if self._closed:
            return

        self._closed = True
        try:
            self._cleanup_stack.close()
        except BaseException:
            logger.exception("Application resource cleanup failed")
            raise
        finally:
            self._started = False

        logger.info("Application lifecycle closed")
