"""PostgreSQL-backed vector store adapter."""

from uuid import UUID

from nexus_ai.db.repositories.document_chunk_repository import (
    SQLAlchemyDocumentChunkRepository,
)
from nexus_ai.models import DocumentChunk


class SQLAlchemyVectorStore:
    """Adapt the PostgreSQL chunk repository to the VectorStore interface."""

    def __init__(
        self,
        chunk_repository: SQLAlchemyDocumentChunkRepository,
    ) -> None:
        """Initialize the vector store."""
        self._chunk_repository = chunk_repository

    def upsert(
        self,
        organization_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunks and embeddings."""
        self._chunk_repository.save_chunks(
            organization_id=organization_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    def delete_by_document_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        """Delete all chunks for a document within an organization."""
        self._chunk_repository.delete_by_document_id(
            organization_id=organization_id,
            document_id=document_id,
        )

    def search(
        self,
        organization_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Search for similar chunks within an organization."""
        return self._chunk_repository.search_similar(
            organization_id=organization_id,
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id,
        )
