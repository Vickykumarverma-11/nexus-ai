"""Tests for typed service interfaces."""

from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from nexus_ai.models import DocumentChunk, DocumentMetadata
from nexus_ai.services.interfaces import (
    DocumentRepository,
    EmbeddingProvider,
    VectorStore,
)


class FakeDocumentStorage:
    """In-memory implementation for testing the storage contract."""

    def __init__(self) -> None:
        self.documents: dict[tuple[UUID, UUID], Path] = {}

    def save(self, source: Path, document: DocumentMetadata) -> Path:
        stored_path = Path("/fake-storage") / document.filename
        key = (document.organization_id, document.document_id)
        self.documents[key] = stored_path
        return stored_path

    def claim_deletion(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
    ) -> bool:
        return self.get_by_id(organization_id, document_id) is not None

    def claim_pending_deletions(
        self,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
        limit: int,
    ) -> list[DocumentMetadata]:
        return []

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        return self.delete(organization_id, document_id)

    def mark_deletion_failed_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        error_message: str,
    ) -> bool:
        return self.get_by_id(organization_id, document_id) is not None

    def get_path(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> Path | None:
        return self.documents.get((organization_id, document_id))

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        return self.documents.pop((organization_id, document_id), None) is not None


def test_fake_storage_implements_document_storage_protocol() -> None:
    storage = FakeDocumentStorage()

    assert callable(storage.save)
    assert callable(storage.get_path)
    assert callable(storage.delete)


def test_fake_storage_saves_and_retrieves_document() -> None:
    storage = FakeDocumentStorage()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )

    stored_path = storage.save(Path("/uploads/report.pdf"), document)

    assert stored_path == Path("/fake-storage/report.pdf")
    assert (
        storage.get_path(
            document.organization_id,
            document.document_id,
        )
        == stored_path
    )


def test_fake_storage_delete_returns_expected_result() -> None:
    storage = FakeDocumentStorage()
    organization_id = uuid4()
    document_id = uuid4()

    storage.documents[(organization_id, document_id)] = Path("/fake-storage/report.pdf")

    assert storage.delete(organization_id, document_id) is True
    assert storage.delete(organization_id, document_id) is False


class FakeEmbeddingProvider:
    """Fake embedding provider for testing the interface contract."""

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            return []
        return [0.1, 0.2, 0.3]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def test_fake_embedding_provider_implements_protocol() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    assert callable(provider.embed)
    assert callable(provider.embed_batch)


def test_fake_embedding_provider_embeds_single_text() -> None:
    provider = FakeEmbeddingProvider()

    result = provider.embed("Nexus AI")

    assert result == [0.1, 0.2, 0.3]
    assert all(isinstance(value, float) for value in result)


def test_fake_embedding_provider_embeds_batch() -> None:
    provider = FakeEmbeddingProvider()

    result = provider.embed_batch(["Nexus AI", "Document search"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.1, 0.2, 0.3],
    ]
    assert len(result) == 2


class FakeDocumentRepository:
    """In-memory implementation for testing the repository contract."""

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

    def claim_deletion(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
    ) -> bool:
        return self.get_by_id(organization_id, document_id) is not None

    def claim_pending_deletions(
        self,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
        limit: int,
    ) -> list[DocumentMetadata]:
        return []

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        return self.delete(organization_id, document_id)

    def mark_deletion_failed_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        error_message: str,
    ) -> bool:
        return self.get_by_id(organization_id, document_id) is not None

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


def test_fake_document_repository_implements_protocol() -> None:
    repository: DocumentRepository = FakeDocumentRepository()

    assert callable(repository.find_by_checksum)
    assert callable(repository.get_by_id)
    assert callable(repository.save)
    assert callable(repository.delete)
    assert callable(repository.claim_deletion)
    assert callable(repository.claim_pending_deletions)
    assert callable(repository.delete_claimed)
    assert callable(repository.mark_deletion_failed_claimed)


def test_fake_repository_saves_and_retrieves_document() -> None:
    repository = FakeDocumentRepository()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )

    saved = repository.save(document)

    assert saved == document
    assert (
        repository.get_by_id(
            document.organization_id,
            document.document_id,
        )
        == document
    )


def test_fake_repository_rejects_wrong_organization() -> None:
    repository = FakeDocumentRepository()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )
    repository.save(document)

    assert repository.get_by_id(uuid4(), document.document_id) is None


def test_fake_repository_finds_document_by_checksum() -> None:
    repository = FakeDocumentRepository()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
        checksum_sha256="a" * 64,
    )
    repository.save(document)

    assert (
        repository.find_by_checksum(
            document.organization_id,
            "a" * 64,
        )
        == document
    )
    assert (
        repository.find_by_checksum(
            document.organization_id,
            "b" * 64,
        )
        is None
    )


def test_fake_repository_deletes_document() -> None:
    repository = FakeDocumentRepository()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )
    repository.save(document)

    assert (
        repository.delete(
            document.organization_id,
            document.document_id,
        )
        is True
    )
    assert (
        repository.delete(
            document.organization_id,
            document.document_id,
        )
        is False
    )


def test_fake_repository_cannot_delete_another_organizations_document() -> None:
    repository = FakeDocumentRepository()
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )
    repository.save(document)

    assert repository.delete(uuid4(), document.document_id) is False
    assert document.document_id in repository.documents


class FakeVectorStore:
    """In-memory implementation for testing the vector store contract."""

    def __init__(self) -> None:
        self.vectors: dict[str, list[tuple[object, list[float]]]] = {}

    def upsert(
        self,
        organization_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self.vectors.setdefault(str(chunk.document_id), []).append(
                (chunk, embedding)
            )

    def delete_by_document_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        self.vectors.pop(str(document_id), None)


def test_fake_vector_store_implements_protocol() -> None:
    store: VectorStore = FakeVectorStore()

    assert callable(store.upsert)
    assert callable(store.delete_by_document_id)


def test_fake_vector_store_saves_chunks_and_embeddings() -> None:
    store = FakeVectorStore()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="RAG retrieves relevant information.",
        chunk_index=0,
        start_char=0,
        end_char=37,
    )
    embedding = [0.1, 0.2, 0.3]

    store.upsert(
        uuid4(),
        [chunk],
        [embedding],
    )

    saved = store.vectors[str(document_id)]

    assert len(saved) == 1
    assert saved[0] == (chunk, embedding)


def test_fake_vector_store_rejects_mismatched_counts() -> None:
    store = FakeVectorStore()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="Test content",
        chunk_index=0,
        start_char=0,
        end_char=12,
    )

    with pytest.raises(ValueError, match="count must match"):
        store.upsert(
            uuid4(),
            [chunk],
            [],
        )


def test_fake_vector_store_deletes_document_vectors() -> None:
    store = FakeVectorStore()
    organization_id = uuid4()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="Test content",
        chunk_index=0,
        start_char=0,
        end_char=12,
    )

    store.upsert(
        organization_id,
        [chunk],
        [[0.1, 0.2, 0.3]],
    )

    store.delete_by_document_id(
        organization_id,
        document_id,
    )

    assert document_id not in store.vectors
