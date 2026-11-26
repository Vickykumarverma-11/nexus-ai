"""Tests for the document ingestion service."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from nexus_ai.application import ApplicationContainer
from nexus_ai.exceptions import (
    DocumentConflictError,
    DocumentProcessingError,
)
from nexus_ai.file_utils import calculate_sha256
from nexus_ai.models import DocumentChunk, DocumentMetadata, DocumentStatus
from nexus_ai.services import document_ingestion
from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.settings import Settings


class FakeDocumentRepository:
    """In-memory document repository for ingestion tests."""

    def __init__(self) -> None:
        self.documents: dict[UUID, DocumentMetadata] = {}

    def find_by_checksum(
        self,
        organization_id: UUID,
        checksum_sha256: str,
    ) -> DocumentMetadata | None:
        return next(
            (
                document
                for document in self.documents.values()
                if document.organization_id == organization_id
                and document.checksum_sha256 == checksum_sha256
            ),
            None,
        )

    def get_by_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> DocumentMetadata | None:
        document = self.documents.get(document_id)

        if document is None or document.organization_id != organization_id:
            return None

        return document

    def save(self, document: DocumentMetadata) -> DocumentMetadata:
        self.documents[document.document_id] = document
        return document

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        document = self.get_by_id(organization_id, document_id)

        if document is None:
            return False

        del self.documents[document_id]
        return True


class FakeDocumentStorage:
    """In-memory storage for ingestion tests."""

    def __init__(self) -> None:
        self.documents: dict[UUID, Path] = {}
        self.deleted_ids: list[UUID] = []

    def save(self, source: Path, document: DocumentMetadata) -> Path:
        self.documents[document.document_id] = source
        return source

    def get_path(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> Path | None:
        return self.documents.get(document_id)

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        self.deleted_ids.append(document_id)
        return self.documents.pop(document_id, None) is not None


class FakeEmbeddingProvider:
    """Fake embedding provider for ingestion tests."""

    def __init__(self, mismatch_count: bool = False) -> None:
        self.mismatch_count = mismatch_count
        self.received_texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = texts

        if self.mismatch_count:
            return []

        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    """Fake vector store for ingestion tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.saved_document_ids: list[UUID] = []
        self.deleted_document_ids: list[UUID] = []

    def upsert(
        self,
        organization_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if self.should_fail:
            raise RuntimeError("Vector storage unavailable")

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        self.saved_document_ids.extend(chunk.document_id for chunk in chunks)

    def delete_by_document_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        self.deleted_document_ids.append(document_id)


def create_service(
    *,
    repository: FakeDocumentRepository | None = None,
    storage: FakeDocumentStorage | None = None,
    embedding_provider: FakeEmbeddingProvider | None = None,
    vector_store: FakeVectorStore | None = None,
) -> DocumentIngestionService:
    """Create an ingestion service with fake dependencies."""
    return DocumentIngestionService(
        repository=repository or FakeDocumentRepository(),
        storage=storage or FakeDocumentStorage(),
        embedding_provider=embedding_provider or FakeEmbeddingProvider(),
        vector_store=vector_store or FakeVectorStore(),
    )


def create_source_file(tmp_path: Path, filename: str = "report.txt") -> Path:
    """Create a temporary source document."""
    source_path = tmp_path / filename
    source_path.write_text(
        "Retrieval augmented generation combines retrieval and generation. "
        "It retrieves relevant information before generating an answer.",
        encoding="utf-8",
    )
    return source_path


def test_successful_document_ingestion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)
    organization_id = uuid4()

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        lambda path: (
            "Retrieval augmented generation combines retrieval and generation."
        ),
    )

    service = create_service(
        repository=repository,
        storage=storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    result = service.ingest(
        source_path=source_path,
        organization_id=organization_id,
        mime_type="text/plain",
    )

    assert result.status == DocumentStatus.COMPLETED
    assert result.organization_id == organization_id
    assert result.checksum_sha256 == calculate_sha256(source_path)
    assert result.processed_at is not None
    assert result.error_message is None

    assert (
        repository.get_by_id(
            result.organization_id,
            result.document_id,
        )
        == result
    )
    assert (
        storage.get_path(
            result.organization_id,
            result.document_id,
        )
        == source_path
    )
    assert len(embedding_provider.received_texts) > 0
    assert result.document_id in vector_store.saved_document_ids


def test_duplicate_document_is_rejected_within_same_organization(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)
    organization_id = uuid4()
    checksum = calculate_sha256(source_path)

    repository = FakeDocumentRepository()
    repository.save(
        DocumentMetadata(
            organization_id=organization_id,
            filename="existing.txt",
            extension=".txt",
            mime_type="text/plain",
            size_bytes=100,
            checksum_sha256=checksum,
        )
    )

    service = create_service(repository=repository)

    with pytest.raises(
        DocumentConflictError,
        match="identical content already exists",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=organization_id,
            mime_type="text/plain",
        )

    assert len(repository.documents) == 1


def test_concurrent_duplicate_conflict_does_not_start_processing(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)
    organization_id = uuid4()

    class ConflictingRepository(FakeDocumentRepository):
        """Simulate a checksum conflict during the initial database insert."""

        def find_by_checksum(
            self,
            organization_id: UUID,
            checksum_sha256: str,
        ) -> DocumentMetadata | None:
            # Simulate both concurrent requests passing the initial check.
            return None

        def save(self, document: DocumentMetadata) -> DocumentMetadata:
            if document.status == DocumentStatus.PENDING:
                raise DocumentConflictError(
                    "A document with identical content already exists "
                    "in this organization."
                )

            return super().save(document)

    repository = ConflictingRepository()
    storage = FakeDocumentStorage()
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    service = create_service(
        repository=repository,
        storage=storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    with pytest.raises(
        DocumentConflictError,
        match="identical content already exists",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=organization_id,
            mime_type="text/plain",
        )

    assert repository.documents == {}
    assert storage.documents == {}
    assert embedding_provider.received_texts == []
    assert vector_store.saved_document_ids == []


def test_same_content_is_allowed_for_different_organizations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)
    first_organization_id = uuid4()
    second_organization_id = uuid4()

    repository = FakeDocumentRepository()

    repository.save(
        DocumentMetadata(
            organization_id=first_organization_id,
            filename="existing.txt",
            extension=".txt",
            mime_type="text/plain",
            size_bytes=source_path.stat().st_size,
            checksum_sha256=calculate_sha256(source_path),
        )
    )

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        lambda path: "This is a test document for ingestion.",
    )

    service = create_service(repository=repository)

    result = service.ingest(
        source_path=source_path,
        organization_id=second_organization_id,
        mime_type="text/plain",
    )

    assert result.organization_id == second_organization_id
    assert result.status == DocumentStatus.COMPLETED
    assert len(repository.documents) == 2


def test_embedding_count_mismatch_marks_document_as_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    embedding_provider = FakeEmbeddingProvider(mismatch_count=True)
    vector_store = FakeVectorStore()

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        lambda path: "This is a test document for ingestion.",
    )

    service = create_service(
        repository=repository,
        storage=storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Embedding count does not match",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.error_message is not None
    assert failed_document.processed_at is None

    assert failed_document.document_id in storage.deleted_ids
    assert vector_store.deleted_document_ids == []


def test_empty_extracted_text_marks_document_as_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    vector_store = FakeVectorStore()

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        lambda path: "",
    )

    service = create_service(
        repository=repository,
        storage=storage,
        vector_store=vector_store,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Document processing produced no text chunks",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.error_message is not None
    assert "no text chunks" in failed_document.error_message.lower()
    assert failed_document.processed_at is None

    assert failed_document.document_id in storage.deleted_ids
    assert vector_store.saved_document_ids == []


def test_extraction_failure_cleans_up_storage_and_marks_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()

    def fail_extraction(path: Path) -> str:
        raise RuntimeError("Extraction failed")

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        fail_extraction,
    )

    service = create_service(
        repository=repository,
        storage=storage,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Document ingestion failed",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.processed_at is None
    assert "Extraction failed" in failed_document.error_message
    assert failed_document.document_id in storage.deleted_ids


def test_storage_failure_marks_document_as_failed(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    class FailingStorage(FakeDocumentStorage):
        def save(
            self,
            source: Path,
            document: DocumentMetadata,
        ) -> Path:
            raise RuntimeError("Storage unavailable")

    storage = FailingStorage()

    service = create_service(
        repository=repository,
        storage=storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Document ingestion failed",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.error_message is not None
    assert "Storage unavailable" in failed_document.error_message
    assert failed_document.processed_at is None

    assert embedding_provider.received_texts == []
    assert vector_store.saved_document_ids == []
    assert storage.deleted_ids == []


def test_vector_upsert_failure_cleans_up_and_marks_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    vector_store = FakeVectorStore(should_fail=True)

    monkeypatch.setattr(
        document_ingestion,
        "extract_text",
        lambda path: "This is a test document for ingestion.",
    )

    service = create_service(
        repository=repository,
        storage=storage,
        vector_store=vector_store,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Document ingestion failed",
    ):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.processed_at is None

    assert failed_document.document_id in storage.deleted_ids
    assert failed_document.document_id in vector_store.deleted_document_ids


def test_document_ingestion_with_real_filesystem_storage(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)
    storage_dir = tmp_path / "application-storage"
    organization_id = uuid4()

    application = ApplicationContainer(
        Settings(storage_dir=storage_dir, _env_file=None)
    )

    repository = FakeDocumentRepository()
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    service = DocumentIngestionService(
        repository=repository,
        storage=application.document_storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    result = service.ingest(
        source_path=source_path,
        organization_id=organization_id,
        mime_type="text/plain",
    )

    stored_path = application.document_storage.get_path(
        organization_id,
        result.document_id,
    )

    assert result.status == DocumentStatus.COMPLETED
    assert stored_path is not None
    assert stored_path.is_file()
    assert stored_path.read_bytes() == source_path.read_bytes()
    assert stored_path.is_relative_to(storage_dir.resolve())
    assert (
        repository.get_by_id(
            result.organization_id,
            result.document_id,
        )
        == result
    )
    assert result.document_id in vector_store.saved_document_ids
    assert len(embedding_provider.received_texts) > 0


def test_real_filesystem_storage_cleanup_on_ingestion_failure(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)
    storage_dir = tmp_path / "application-storage"
    organization_id = uuid4()

    application = ApplicationContainer(
        Settings(storage_dir=storage_dir, _env_file=None)
    )

    repository = FakeDocumentRepository()
    vector_store = FakeVectorStore(should_fail=True)

    service = DocumentIngestionService(
        repository=repository,
        storage=application.document_storage,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=vector_store,
    )

    with pytest.raises(DocumentProcessingError):
        service.ingest(
            source_path=source_path,
            organization_id=organization_id,
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert (
        application.document_storage.get_path(
            organization_id,
            failed_document.document_id,
        )
        is None
    )
    assert vector_store.deleted_document_ids == [failed_document.document_id]


def test_stored_content_checksum_mismatch_fails_ingestion(
    tmp_path: Path,
) -> None:
    source_path = create_source_file(tmp_path)

    repository = FakeDocumentRepository()
    storage = FakeDocumentStorage()
    vector_store = FakeVectorStore()

    original_save = storage.save

    def save_modified_content(
        source: Path,
        document: DocumentMetadata,
    ) -> Path:
        original_save(source, document)
        modified_path = tmp_path / "modified.txt"
        modified_path.write_text(
            "Different content",
            encoding="utf-8",
        )
        storage.documents[document.document_id] = modified_path
        return modified_path

    storage.save = save_modified_content

    service = create_service(
        repository=repository,
        storage=storage,
        vector_store=vector_store,
    )

    with pytest.raises(DocumentProcessingError):
        service.ingest(
            source_path=source_path,
            organization_id=uuid4(),
            mime_type="text/plain",
        )

    failed_document = next(iter(repository.documents.values()))

    assert failed_document.status == DocumentStatus.FAILED
    assert failed_document.document_id in storage.deleted_ids
    assert vector_store.saved_document_ids == []
