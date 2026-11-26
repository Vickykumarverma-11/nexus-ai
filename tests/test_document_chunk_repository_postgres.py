"""PostgreSQL integration tests for document chunk vector storage."""

import os
from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.models.document import DocumentModel
from nexus_ai.db.repositories.document_chunk_repository import (
    SQLAlchemyDocumentChunkRepository,
)
from nexus_ai.models import DocumentChunk

EMBEDDING_DIMENSIONS = 768


@pytest.fixture
def postgres_chunk_repository() -> Generator[
    tuple[SQLAlchemyDocumentChunkRepository, sessionmaker[Session]]
]:
    """Create a repository connected to the dedicated PostgreSQL test DB."""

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

    try:
        repository = SQLAlchemyDocumentChunkRepository(
            session_factory,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

        yield repository, session_factory

    finally:
        engine.dispose()


def create_test_document(
    session: Session,
    *,
    organization_id,
):
    """Create a real document record for chunk integration tests."""

    document = DocumentModel(
        document_id=uuid4(),
        organization_id=organization_id,
        filename="vector-test.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
        checksum_sha256=uuid4().hex * 2,
        metadata_json={"category": "integration-test"},
    )

    session.add(document)
    session.flush()

    return document


def create_embedding(axis: int, value: float = 1.0) -> list[float]:
    """Create a deterministic embedding vector."""

    embedding = [0.0] * EMBEDDING_DIMENSIONS
    embedding[axis] = value

    return embedding


def create_chunk(
    document_id,
    *,
    chunk_index: int,
    content: str,
    start_char: int,
    end_char: int,
    metadata: dict | None = None,
) -> DocumentChunk:
    """Create a domain chunk for integration testing."""

    return DocumentChunk(
        document_id=document_id,
        content=content,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=end_char,
        metadata=metadata or {},
    )


def cleanup_documents(
    session_factory: sessionmaker[Session],
    document_ids: list,
) -> None:
    """Delete test documents and their dependent chunks."""

    if not document_ids:
        return

    with session_factory() as session, session.begin():
        session.execute(
            DocumentModel.__table__.delete().where(
                DocumentModel.document_id.in_(document_ids)
            )
        )


def test_save_and_retrieve_chunks(
    postgres_chunk_repository,
) -> None:
    """Chunks and their metadata must survive a database round trip."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_ids.append(document.document_id)

        chunks = [
            create_chunk(
                document_ids[0],
                chunk_index=0,
                content="First chunk",
                start_char=0,
                end_char=11,
                metadata={"section": "intro"},
            ),
            create_chunk(
                document_ids[0],
                chunk_index=1,
                content="Second chunk",
                start_char=12,
                end_char=24,
                metadata={"section": "body"},
            ),
        ]

        embeddings = [
            create_embedding(0),
            create_embedding(1),
        ]

        repository.save_chunks(
            organization_id,
            chunks,
            embeddings,
        )

        retrieved = repository.get_chunks_by_document(
            organization_id,
            document_ids[0],
        )

        assert len(retrieved) == 2

        assert retrieved[0].chunk_index == 0
        assert retrieved[0].content == "First chunk"
        assert retrieved[0].start_char == 0
        assert retrieved[0].end_char == 11

        assert retrieved[1].chunk_index == 1
        assert retrieved[1].content == "Second chunk"
        assert retrieved[1].start_char == 12
        assert retrieved[1].end_char == 24

        assert retrieved[0].metadata["section"] == "intro"
        assert retrieved[1].metadata["section"] == "body"

    finally:
        cleanup_documents(session_factory, document_ids)


def test_vector_search_returns_results_by_similarity(
    postgres_chunk_repository,
) -> None:
    """Vector search must rank chunks by cosine similarity."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_ids.append(document.document_id)

        chunks = [
            create_chunk(
                document_ids[0],
                chunk_index=0,
                content="Exact match",
                start_char=0,
                end_char=11,
            ),
            create_chunk(
                document_ids[0],
                chunk_index=1,
                content="Orthogonal vector",
                start_char=12,
                end_char=29,
            ),
            create_chunk(
                document_ids[0],
                chunk_index=2,
                content="Opposite vector",
                start_char=30,
                end_char=45,
            ),
        ]

        embeddings = [
            create_embedding(0, 1.0),
            create_embedding(1, 1.0),
            create_embedding(0, -1.0),
        ]

        repository.save_chunks(
            organization_id,
            chunks,
            embeddings,
        )

        results = repository.search_similar(
            organization_id,
            create_embedding(0, 1.0),
            top_k=3,
        )

        assert len(results) == 3

        assert results[0][0].content == "Exact match"
        assert results[0][1] == pytest.approx(1.0, abs=0.001)

        assert results[1][0].content == "Orthogonal vector"
        assert results[1][1] == pytest.approx(0.0, abs=0.001)

        assert results[2][0].content == "Opposite vector"
        assert results[2][1] == pytest.approx(-1.0, abs=0.001)

    finally:
        cleanup_documents(session_factory, document_ids)


def test_vector_search_respects_top_k(
    postgres_chunk_repository,
) -> None:
    """Vector search must return no more than top_k results."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_ids.append(document.document_id)

        chunks = [
            create_chunk(
                document_ids[0],
                chunk_index=index,
                content=f"Chunk {index}",
                start_char=index * 10,
                end_char=index * 10 + 7,
            )
            for index in range(5)
        ]

        embeddings = [
            create_embedding(index % EMBEDDING_DIMENSIONS) for index in range(5)
        ]

        repository.save_chunks(
            organization_id,
            chunks,
            embeddings,
        )

        results = repository.search_similar(
            organization_id,
            create_embedding(0),
            top_k=2,
        )

        assert len(results) == 2

    finally:
        cleanup_documents(session_factory, document_ids)


def test_vector_search_is_isolated_by_organization(
    postgres_chunk_repository,
) -> None:
    """Search results must never cross organization boundaries."""

    repository, session_factory = postgres_chunk_repository

    organization_a = uuid4()
    organization_b = uuid4()

    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document_a = create_test_document(
                session,
                organization_id=organization_a,
            )
            document_b = create_test_document(
                session,
                organization_id=organization_b,
            )

            document_ids.extend(
                [
                    document_a.document_id,
                    document_b.document_id,
                ]
            )

        repository.save_chunks(
            organization_a,
            [
                create_chunk(
                    document_ids[0],
                    chunk_index=0,
                    content="Organization A secret",
                    start_char=0,
                    end_char=21,
                ),
            ],
            [create_embedding(0)],
        )

        repository.save_chunks(
            organization_b,
            [
                create_chunk(
                    document_ids[1],
                    chunk_index=0,
                    content="Organization B secret",
                    start_char=0,
                    end_char=21,
                ),
            ],
            [create_embedding(0)],
        )

        results_a = repository.search_similar(
            organization_a,
            create_embedding(0),
            top_k=10,
        )

        results_b = repository.search_similar(
            organization_b,
            create_embedding(0),
            top_k=10,
        )

        assert len(results_a) == 1
        assert results_a[0][0].content == "Organization A secret"

        assert len(results_b) == 1
        assert results_b[0][0].content == "Organization B secret"

    finally:
        cleanup_documents(session_factory, document_ids)


def test_vector_search_can_filter_by_document(
    postgres_chunk_repository,
) -> None:
    """Search can be restricted to a specific document."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document_a = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_b = create_test_document(
                session,
                organization_id=organization_id,
            )

            document_ids.extend(
                [
                    document_a.document_id,
                    document_b.document_id,
                ]
            )

        repository.save_chunks(
            organization_id,
            [
                create_chunk(
                    document_ids[0],
                    chunk_index=0,
                    content="Document A",
                    start_char=0,
                    end_char=10,
                ),
            ],
            [create_embedding(0)],
        )

        repository.save_chunks(
            organization_id,
            [
                create_chunk(
                    document_ids[1],
                    chunk_index=0,
                    content="Document B",
                    start_char=0,
                    end_char=10,
                ),
            ],
            [create_embedding(0)],
        )

        results = repository.search_similar(
            organization_id,
            create_embedding(0),
            top_k=10,
            document_id=document_ids[1],
        )

        assert len(results) == 1
        assert results[0][0].document_id == document_ids[1]
        assert results[0][0].content == "Document B"

    finally:
        cleanup_documents(session_factory, document_ids)


def test_delete_chunks_by_document(
    postgres_chunk_repository,
) -> None:
    """Deleting a document's chunks must remove its vectors."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_ids.append(document.document_id)

        chunks = [
            create_chunk(
                document_ids[0],
                chunk_index=index,
                content=f"Chunk {index}",
                start_char=index * 10,
                end_char=index * 10 + 7,
            )
            for index in range(3)
        ]

        repository.save_chunks(
            organization_id,
            chunks,
            [
                create_embedding(0),
                create_embedding(1),
                create_embedding(2),
            ],
        )

        deleted_count = repository.delete_by_document_id(
            organization_id,
            document_ids[0],
        )

        remaining = repository.get_chunks_by_document(
            organization_id,
            document_ids[0],
        )

        assert deleted_count == 3
        assert remaining == []

    finally:
        cleanup_documents(session_factory, document_ids)


def test_save_chunks_rejects_wrong_embedding_dimensions(
    postgres_chunk_repository,
) -> None:
    """Invalid embedding dimensions must be rejected before persistence."""

    repository, session_factory = postgres_chunk_repository

    organization_id = uuid4()
    document_ids = []

    try:
        with session_factory() as session, session.begin():
            document = create_test_document(
                session,
                organization_id=organization_id,
            )
            document_ids.append(document.document_id)

        chunk = create_chunk(
            document_ids[0],
            chunk_index=0,
            content="Invalid embedding",
            start_char=0,
            end_char=16,
        )

        with pytest.raises(ValueError, match="dimensions"):
            repository.save_chunks(
                organization_id,
                [chunk],
                [[0.1, 0.2, 0.3]],
            )

        assert (
            repository.get_chunks_by_document(
                organization_id,
                document_ids[0],
            )
            == []
        )

    finally:
        cleanup_documents(session_factory, document_ids)


def test_vector_search_rejects_invalid_top_k(
    postgres_chunk_repository,
) -> None:
    """top_k must be positive."""

    repository, _ = postgres_chunk_repository

    with pytest.raises(ValueError, match="top_k"):
        repository.search_similar(
            uuid4(),
            create_embedding(0),
            top_k=0,
        )
