"""End-to-end PostgreSQL integration tests for document ingestion."""

import os
from collections.abc import Generator
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.repositories.document_chunk_repository import (
    SQLAlchemyDocumentChunkRepository,
)
from nexus_ai.db.repositories.document_repository import (
    SQLAlchemyDocumentRepository,
)
from nexus_ai.db.repositories.vector_store import SQLAlchemyVectorStore
from nexus_ai.models import DocumentMetadata
from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.services.filesystem_storage import FileSystemDocumentStorage

EMBEDDING_DIMENSIONS = 768


class FakeEmbeddingProvider:
    """Return deterministic embeddings without calling an external API."""

    def __init__(self) -> None:
        self.received_texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.received_texts.append(text)
        return [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.received_texts.extend(texts)
        return [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1) for _ in texts]


@pytest.fixture
def postgres_ingestion_dependencies(
    tmp_path: Path,
) -> Generator[
    tuple[
        DocumentIngestionService,
        SQLAlchemyDocumentRepository,
        SQLAlchemyDocumentChunkRepository,
        FileSystemDocumentStorage,
        sessionmaker[Session],
    ]
]:
    """Build the real ingestion pipeline against the PostgreSQL test DB."""

    database_url = os.getenv("NEXUS_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("NEXUS_TEST_DATABASE_URL is not configured")

    engine = create_engine(database_url, pool_pre_ping=True)

    if engine.dialect.name != "postgresql":
        engine.dispose()
        pytest.fail("PostgreSQL integration tests require PostgreSQL")

    session_factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    document_repository = SQLAlchemyDocumentRepository(session_factory)

    chunk_repository = SQLAlchemyDocumentChunkRepository(
        session_factory,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
    )

    vector_store = SQLAlchemyVectorStore(chunk_repository)

    storage = FileSystemDocumentStorage(tmp_path / "integration-storage")

    embedding_provider = FakeEmbeddingProvider()

    service = DocumentIngestionService(
        repository=document_repository,
        storage=storage,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    try:
        yield (
            service,
            document_repository,
            chunk_repository,
            storage,
            session_factory,
        )
    finally:
        engine.dispose()


def test_complete_document_ingestion_with_postgres(
    tmp_path: Path,
    postgres_ingestion_dependencies,
) -> None:
    """Ingest a real text file and verify metadata, chunks and vector search."""

    (
        service,
        document_repository,
        chunk_repository,
        storage,
        _session_factory,
    ) = postgres_ingestion_dependencies

    organization_id = uuid4()

    source_path = tmp_path / "integration-report.txt"
    source_path.write_text(
        (
            "Nexus AI document ingestion integration test. "
            "This document contains useful information about "
            "retrieval augmented generation, embeddings, "
            "semantic search, document processing and vector databases. "
        )
        * 30,
        encoding="utf-8",
    )

    document: DocumentMetadata | None = None

    try:
        # 1. Execute the actual ingestion service.
        document = service.ingest(
            source_path=source_path,
            organization_id=organization_id,
            mime_type="text/plain",
            source="postgres-integration-test",
        )

        # 2. Verify persisted document metadata.
        assert document.status.value == "completed"
        assert document.filename == "integration-report.txt"
        assert document.organization_id == organization_id

        persisted_document = document_repository.get_by_id(
            organization_id,
            document.document_id,
        )

        assert persisted_document is not None
        assert persisted_document.status.value == "completed"
        assert persisted_document.checksum_sha256 == document.checksum_sha256

        # 3. Verify actual filesystem storage.
        stored_path = storage.get_path(
            organization_id,
            document.document_id,
        )

        assert stored_path is not None
        assert stored_path.is_file()
        assert stored_path.read_bytes() == source_path.read_bytes()

        # 4. Verify chunks and embeddings persisted in PostgreSQL.
        chunks = chunk_repository.get_chunks_by_document(
            organization_id,
            document.document_id,
        )

        assert len(chunks) > 0
        assert chunks[0].chunk_index == 0
        assert all(chunk.content.strip() for chunk in chunks)

        # 5. Verify pgvector similarity search.
        query_embedding = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)

        results = chunk_repository.search_similar(
            organization_id,
            query_embedding,
            top_k=5,
            document_id=document.document_id,
        )

        assert len(results) > 0
        assert results[0][1] == pytest.approx(1.0, abs=0.001)

        # 6. Verify tenant isolation.
        another_organization_id = uuid4()

        assert (
            document_repository.get_by_id(
                another_organization_id,
                document.document_id,
            )
            is None
        )

        assert (
            chunk_repository.get_chunks_by_document(
                another_organization_id,
                document.document_id,
            )
            == []
        )

        assert (
            chunk_repository.search_similar(
                another_organization_id,
                query_embedding,
                top_k=5,
            )
            == []
        )

    finally:
        if document is not None:
            storage.delete(organization_id, document.document_id)
            document_repository.delete(
                organization_id,
                document.document_id,
            )
