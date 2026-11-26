"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from nexus_ai.api.routes.documents import router as documents_router
from nexus_ai.api.routes.rag import router as rag_router
from nexus_ai.api.routes.retrieval import router as retrieval_router
from nexus_ai.application import ApplicationContainer
from nexus_ai.lifecycle import ApplicationLifecycle
from nexus_ai.services.document_deletion_worker import (
    DocumentDeletionRecoveryWorker,
)
from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.services.document_rag import DocumentRAGService
from nexus_ai.services.document_retrieval import DocumentRetrievalService
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
)
from nexus_ai.services.interfaces import (
    DocumentRepository,
    DocumentStorage,
    MembershipRepository,
)
from nexus_ai.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    document_repository: DocumentRepository | None = None,
    document_storage: DocumentStorage | None = None,
    document_ingestion_service: DocumentIngestionService | None = None,
    document_retrieval_service: DocumentRetrievalService | None = None,
    document_rag_service: DocumentRAGService | None = None,
    identity_synchronization_service: IdentitySynchronizationService | None = None,
    membership_repository: MembershipRepository | None = None,
) -> FastAPI:
    """Create the Nexus AI HTTP application."""

    configured_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize and release application resources."""
        if document_repository is not None:
            application.state.document_repository = document_repository
            application.state.document_storage = document_storage
            application.state.document_ingestion_service = document_ingestion_service
            application.state.document_retrieval_service = document_retrieval_service
            application.state.document_rag_service = document_rag_service
            application.state.identity_synchronization_service = (
                identity_synchronization_service
            )
            application.state.membership_repository = membership_repository
            yield
            return

        container = ApplicationContainer(configured_settings)
        lifecycle = ApplicationLifecycle(application=container)
        recovery_worker: DocumentDeletionRecoveryWorker | None = None

        try:
            lifecycle.start()

            application.state.document_repository = container.document_repository
            application.state.document_storage = container.document_storage
            application.state.membership_repository = container.membership_repository
            application.state.document_ingestion_service = (
                container.get_document_ingestion_service
            )
            application.state.document_retrieval_service = (
                container.get_document_retrieval_service
            )
            application.state.document_rag_service = container.get_document_rag_service
            application.state.identity_synchronization_service = (
                container.identity_synchronization_service
            )
            application.state.membership_repository = container.membership_repository

            if configured_settings.document_deletion_recovery_enabled:
                recovery_worker = DocumentDeletionRecoveryWorker(
                    recovery_service=(container.document_deletion_recovery_service),
                    interval_seconds=(
                        configured_settings.document_deletion_recovery_interval_seconds
                    ),
                    batch_size=(
                        configured_settings.document_deletion_recovery_batch_size
                    ),
                )
                await recovery_worker.start()

            yield

        finally:
            if recovery_worker is not None:
                await recovery_worker.stop()

            lifecycle.close()

    application = FastAPI(
        title="Nexus AI",
        description="Enterprise AI knowledge retrieval platform.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = configured_settings

    application.include_router(
        documents_router,
        prefix=configured_settings.api_prefix,
    )
    application.include_router(
        retrieval_router,
        prefix=configured_settings.api_prefix,
    )
    application.include_router(
        rag_router,
        prefix=configured_settings.api_prefix,
    )

    return application
