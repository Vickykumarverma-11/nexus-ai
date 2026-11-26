"""Application dependency composition."""

import logging
import tempfile

from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from nexus_ai.db.repositories import (
    SQLAlchemyDocumentChunkRepository,
    SQLAlchemyDocumentRepository,
    SQLAlchemyMembershipRepository,
    SQLAlchemyVectorStore,
)
from nexus_ai.db.session import create_database_engine, create_session_factory
from nexus_ai.exceptions import DatabaseConnectionError, DocumentStorageError
from nexus_ai.services.document_deletion import DocumentDeletionService
from nexus_ai.services.document_deletion_recovery import (
    DocumentDeletionRecoveryService,
)
from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.services.document_rag import DocumentRAGService
from nexus_ai.services.document_retrieval import DocumentRetrievalService
from nexus_ai.services.embeddings import get_embedding_provider
from nexus_ai.services.filesystem_storage import FileSystemDocumentStorage
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
)
from nexus_ai.services.ollama_generation import OllamaGenerationProvider
from nexus_ai.settings import Settings

logger = logging.getLogger(__name__)


class ApplicationContainer:
    """Initialize and expose application-level dependencies."""

    def __init__(self, settings: Settings) -> None:
        """Build dependencies using application configuration."""
        self.settings = settings
        self._embedding_provider = None
        self._llm_provider: OllamaGenerationProvider | None = None
        self._document_rag_service: DocumentRAGService | None = None

        storage_dir = settings.storage_dir.expanduser().resolve()

        try:
            storage_dir.mkdir(parents=True, exist_ok=True)

            if not storage_dir.is_dir():
                raise DocumentStorageError(
                    "Configured storage path is not a directory."
                )

            with tempfile.TemporaryFile(dir=storage_dir):
                pass

        except DocumentStorageError:
            raise
        except OSError as exc:
            logger.exception("Document storage initialization failed")
            raise DocumentStorageError(
                "Document storage is unavailable or not writable."
            ) from exc

        self.document_storage = FileSystemDocumentStorage(
            base_dir=storage_dir,
        )

        self.database_engine: Engine = create_database_engine(settings)
        self.session_factory = create_session_factory(self.database_engine)
        self.membership_repository = SQLAlchemyMembershipRepository(
            self.session_factory,
        )

        self.identity_synchronization_service = IdentitySynchronizationService(
            self.membership_repository,
        )

        self.document_repository = SQLAlchemyDocumentRepository(
            self.session_factory,
        )

        self.document_chunk_repository = SQLAlchemyDocumentChunkRepository(
            self.session_factory,
            embedding_dimensions=settings.embedding_dimensions,
        )

        self.vector_store = SQLAlchemyVectorStore(
            self.document_chunk_repository,
        )
        self._document_ingestion_service: DocumentIngestionService | None = None
        self._document_retrieval_service: DocumentRetrievalService | None = None
        self.document_deletion_service = DocumentDeletionService(
            repository=self.document_repository,
            storage=self.document_storage,
        )

        self.document_deletion_recovery_service = DocumentDeletionRecoveryService(
            repository=self.document_repository,
            deletion_service=self.document_deletion_service,
        )

    def start(self) -> None:
        """Verify that the configured database is reachable."""
        try:
            with self.database_engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError as exc:
            logger.exception("Database connection failed during startup")
            raise DatabaseConnectionError(
                "Unable to connect to the configured database."
            ) from exc

    def close(self) -> None:
        """Release application-owned resources."""
        for provider in (
            self._embedding_provider,
            self._llm_provider,
        ):
            if provider is not None:
                close_provider = getattr(provider, "close", None)

                if callable(close_provider):
                    close_provider()

        self._embedding_provider = None
        self._llm_provider = None

        self.database_engine.dispose()
        logger.info("Application resources disposed")

    def _get_embedding_provider(self):
        """Create and cache the shared embedding provider on demand."""
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider(self.settings)

        return self._embedding_provider

    def get_document_ingestion_service(self) -> DocumentIngestionService:
        """Create and cache the document ingestion service on demand."""
        if self._document_ingestion_service is None:
            self._document_ingestion_service = DocumentIngestionService(
                repository=self.document_repository,
                storage=self.document_storage,
                embedding_provider=self._get_embedding_provider(),
                vector_store=self.vector_store,
            )

        return self._document_ingestion_service

    def get_document_retrieval_service(self) -> DocumentRetrievalService:
        """Create and cache the document retrieval service on demand."""
        if self._document_retrieval_service is None:
            self._document_retrieval_service = DocumentRetrievalService(
                embedding_provider=self._get_embedding_provider(),
                vector_store=self.vector_store,
            )

        return self._document_retrieval_service

    def get_llm_provider(self) -> OllamaGenerationProvider:
        """Create and cache the LLM provider on demand."""
        if self._llm_provider is None:
            self._llm_provider = OllamaGenerationProvider(self.settings)

        return self._llm_provider

    def get_document_rag_service(self) -> DocumentRAGService:
        """Create and cache the document RAG service on demand."""
        if self._document_rag_service is None:
            self._document_rag_service = DocumentRAGService(
                retrieval_service=self.get_document_retrieval_service(),
                llm_provider=self.get_llm_provider(),
            )

        return self._document_rag_service
