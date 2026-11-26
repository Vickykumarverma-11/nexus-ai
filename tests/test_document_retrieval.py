"""Tests for the document retrieval service."""

from uuid import uuid4

import pytest

from nexus_ai.models import DocumentChunk
from nexus_ai.services.document_retrieval import DocumentRetrievalService


class FakeEmbeddingProvider:
    """Fake embedding provider for retrieval tests."""

    def __init__(self) -> None:
        self.received_queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.received_queries.append(text)
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    """Fake vector store for retrieval tests."""

    def __init__(self) -> None:
        self.received_arguments: dict | None = None
        self.results: list[tuple[DocumentChunk, float]] = []

    def search(
        self,
        organization_id,
        query_embedding,
        *,
        top_k=5,
        document_id=None,
    ):
        self.received_arguments = {
            "organization_id": organization_id,
            "query_embedding": query_embedding,
            "top_k": top_k,
            "document_id": document_id,
        }
        return self.results


def create_service():
    """Create a retrieval service with fake dependencies."""
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    service = DocumentRetrievalService(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    return service, embedding_provider, vector_store


def test_successful_retrieval():
    service, embedding_provider, vector_store = create_service()

    organization_id = uuid4()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="Nexus AI uses nomic-embed-text for embeddings.",
        chunk_index=0,
        start_char=0,
        end_char=48,
    )

    vector_store.results = [(chunk, 0.92)]

    results = service.search(
        organization_id=organization_id,
        query="Which embedding model does Nexus AI use?",
        top_k=3,
        document_id=document_id,
    )

    assert results == [(chunk, 0.92)]
    assert embedding_provider.received_queries == [
        "Which embedding model does Nexus AI use?"
    ]

    assert vector_store.received_arguments == {
        "organization_id": organization_id,
        "query_embedding": [0.1, 0.2, 0.3],
        "top_k": 3,
        "document_id": document_id,
    }


def test_retrieval_uses_default_top_k():
    service, _, vector_store = create_service()

    service.search(
        organization_id=uuid4(),
        query="What is Nexus AI?",
    )

    assert vector_store.received_arguments["top_k"] == 5
    assert vector_store.received_arguments["document_id"] is None


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query_is_rejected(query: str):
    service, embedding_provider, vector_store = create_service()

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.search(
            organization_id=uuid4(),
            query=query,
        )

    assert embedding_provider.received_queries == []
    assert vector_store.received_arguments is None


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(top_k: int):
    service, embedding_provider, vector_store = create_service()

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        service.search(
            organization_id=uuid4(),
            query="What is Nexus AI?",
            top_k=top_k,
        )

    assert embedding_provider.received_queries == []
    assert vector_store.received_arguments is None
