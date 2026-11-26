"""Command-line entry point for Nexus AI."""

import logging

from pydantic import ValidationError

from nexus_ai import __version__
from nexus_ai.application import ApplicationContainer
from nexus_ai.lifecycle import ApplicationLifecycle
from nexus_ai.settings import get_settings

logger = logging.getLogger(__name__)


def main() -> None:
    """Validate configuration and run the application."""
    try:
        settings = get_settings()
    except ValidationError:
        logger.exception("Application startup failed: invalid configuration")
        raise

    application = ApplicationContainer(settings)
    lifecycle = ApplicationLifecycle(application=application)

    try:
        lifecycle.start()
        print(f"{settings.app_name} {__version__}")
    finally:
        lifecycle.close()


if __name__ == "__main__":
    main()
