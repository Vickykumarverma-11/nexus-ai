"""Retrieve relevant document chunks for a search query."""

from uuid import UUID

from nexus_ai.models import DocumentChunk
from nexus_ai.services.interfaces import EmbeddingProvider, VectorStore


class DocumentRetrievalService:
    """Generate query embeddings and retrieve relevant document chunks."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        """Initialize retrieval dependencies."""
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    def search(
        self,
        organization_id: UUID,
        query: str,
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Retrieve the most relevant chunks for a query."""
        if not query.strip():
            raise ValueError("Query must not be empty or whitespace-only.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self._embedding_provider.embed_query(query)

        return self._vector_store.search(
            organization_id=organization_id,
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id,
        )
