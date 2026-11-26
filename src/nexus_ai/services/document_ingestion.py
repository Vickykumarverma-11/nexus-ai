"""Orchestrate document ingestion into the Nexus AI knowledge base."""

from contextlib import suppress
from pathlib import Path
from uuid import UUID

from nexus_ai.exceptions import (
    DocumentConflictError,
    DocumentProcessingError,
)
from nexus_ai.file_utils import (
    calculate_sha256,
    sanitize_filename,
    validate_file_extension,
)
from nexus_ai.models import (
    ChunkingConfig,
    DocumentMetadata,
    DocumentStatus,
    utc_now,
)
from nexus_ai.services.document_chunker import (
    chunk_document,
    chunk_document_by_structure,
)
from nexus_ai.services.document_extractor import extract_text
from nexus_ai.services.interfaces import (
    DocumentRepository,
    DocumentStorage,
    EmbeddingProvider,
    VectorStore,
)


class DocumentIngestionService:
    """Coordinate document validation, processing, and vector persistence."""

    def __init__(
        self,
        repository: DocumentRepository,
        storage: DocumentStorage,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        chunking_config: ChunkingConfig | None = None,
    ) -> None:
        """Initialize ingestion dependencies."""
        self._repository = repository
        self._storage = storage
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._chunking_config = chunking_config or ChunkingConfig()

    def ingest(
        self,
        source_path: Path,
        organization_id: UUID,
        mime_type: str,
        source: str | None = None,
    ) -> DocumentMetadata:
        """Validate, process, and persist a document and its embeddings."""
        if not source_path.is_file():
            raise DocumentProcessingError(
                "Source document does not exist or is not a regular file."
            )

        try:
            extension = validate_file_extension(source_path.name)
            filename = sanitize_filename(source_path.name)
            checksum = calculate_sha256(source_path)
            size_bytes = source_path.stat().st_size
        except OSError as exc:
            raise DocumentProcessingError(
                "Unable to inspect the source document."
            ) from exc

        duplicate = self._repository.find_by_checksum(
            organization_id,
            checksum,
        )

        if duplicate is not None:
            raise DocumentConflictError(
                "A document with identical content already exists in this organization."
            )

        document = DocumentMetadata(
            organization_id=organization_id,
            filename=filename,
            extension=extension,
            mime_type=mime_type,
            size_bytes=size_bytes,
            source=source,
            checksum_sha256=checksum,
        )

        document = self._repository.save(document)

        stored = False
        vector_upsert_attempted = False

        try:
            document = self._transition(
                document,
                status=DocumentStatus.PROCESSING,
            )
            document = self._repository.save(document)

            stored_path = self._storage.save(source_path, document)
            stored = True

            stored_checksum = calculate_sha256(stored_path)

            if stored_checksum != checksum:
                raise DocumentProcessingError(
                    "Stored document content does not match source checksum."
                )

            extracted_text = extract_text(stored_path)

            chunk_metadata = {
                "organization_id": str(organization_id),
                "filename": filename,
                "source": source or "",
            }

            if extension == ".md":
                chunks = chunk_document_by_structure(
                    extracted_text,
                    document.document_id,
                    config=self._chunking_config,
                    metadata=chunk_metadata,
                )
            else:
                chunks = chunk_document(
                    extracted_text,
                    document.document_id,
                    config=self._chunking_config,
                    metadata=chunk_metadata,
                )

            if not chunks:
                raise DocumentProcessingError(
                    "Document processing produced no text chunks."
                )

            embeddings = self._embedding_provider.embed_batch(
                [chunk.content for chunk in chunks]
            )

            if len(embeddings) != len(chunks):
                raise DocumentProcessingError(
                    "Embedding count does not match the number of chunks."
                )

            vector_upsert_attempted = True
            self._vector_store.upsert(
                organization_id=organization_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            document = self._transition(
                document,
                status=DocumentStatus.COMPLETED,
                processed_at=utc_now(),
            )

            return self._repository.save(document)

        except Exception as exc:
            if vector_upsert_attempted:
                with suppress(Exception):
                    self._vector_store.delete_by_document_id(
                        organization_id=document.organization_id,
                        document_id=document.document_id,
                    )

            if stored:
                with suppress(Exception):
                    self._storage.delete(
                        document.organization_id,
                        document.document_id,
                    )

            error_message = str(exc).strip() or "Document processing failed."

            failed_document = self._transition(
                document,
                status=DocumentStatus.FAILED,
                error_message=error_message[:2000],
            )

            with suppress(Exception):
                self._repository.save(failed_document)

            if isinstance(exc, DocumentProcessingError):
                raise

            raise DocumentProcessingError("Document ingestion failed.") from exc

    @staticmethod
    def _transition(
        document: DocumentMetadata,
        *,
        status: DocumentStatus,
        processed_at=None,
        error_message: str | None = None,
    ) -> DocumentMetadata:
        """Create a new document model for a validated lifecycle transition."""
        return DocumentMetadata.model_validate(
            document.model_dump()
            | {
                "status": status,
                "processed_at": processed_at,
                "error_message": error_message,
            }
        )
