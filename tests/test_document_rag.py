"""Tests for the document RAG service."""

from uuid import uuid4

import pytest

from nexus_ai.models import DocumentChunk
from nexus_ai.services.document_rag import DocumentRAGService


class FakeRetrievalService:
    """Fake document retrieval service."""

    def __init__(self) -> None:
        self.results: list[tuple[DocumentChunk, float]] = []
        self.received_arguments: dict | None = None

    def search(
        self,
        organization_id,
        query,
        *,
        top_k=5,
        document_id=None,
    ):
        self.received_arguments = {
            "organization_id": organization_id,
            "query": query,
            "top_k": top_k,
            "document_id": document_id,
        }
        return self.results


class FakeLLMProvider:
    """Fake language model provider."""

    def __init__(self) -> None:
        self.received_prompt: str | None = None
        self.received_system_prompt: str | None = None
        self.response = "Nexus AI uses nomic-embed-text."

    def generate(self, prompt, *, system_prompt=None):
        self.received_prompt = prompt
        self.received_system_prompt = system_prompt
        return self.response


def create_service():
    """Create a RAG service with fake dependencies."""
    retrieval_service = FakeRetrievalService()
    llm_provider = FakeLLMProvider()

    service = DocumentRAGService(
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
    )

    return service, retrieval_service, llm_provider


def test_successful_answer_generation():
    service, retrieval_service, llm_provider = create_service()

    organization_id = uuid4()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="Nexus AI uses nomic-embed-text for embeddings.",
        chunk_index=0,
        start_char=0,
        end_char=48,
    )

    retrieval_service.results = [(chunk, 0.92)]

    result = service.ask(
        organization_id=organization_id,
        query="Which embedding model does Nexus AI use?",
    )

    assert result["answer"] == "Nexus AI uses nomic-embed-text."
    assert result["sources"] == [
        {
            "chunk_id": chunk.chunk_id,
            "document_id": document_id,
            "content": chunk.content,
            "chunk_index": 0,
            "similarity_score": 0.92,
        }
    ]

    assert llm_provider.received_prompt is not None
    assert llm_provider.received_system_prompt is not None


def test_retrieved_context_is_passed_to_llm():
    service, retrieval_service, llm_provider = create_service()

    chunk = DocumentChunk(
        document_id=uuid4(),
        content="PostgreSQL stores document vectors using pgvector.",
        chunk_index=0,
        start_char=0,
        end_char=52,
    )

    retrieval_service.results = [(chunk, 0.85)]

    service.ask(
        organization_id=uuid4(),
        query="How are vectors stored?",
    )

    assert chunk.content in llm_provider.received_prompt
    assert str(chunk.chunk_id) in llm_provider.received_prompt
    assert "How are vectors stored?" in llm_provider.received_prompt


def test_system_prompt_instructs_llm_to_use_document_context():
    service, retrieval_service, llm_provider = create_service()

    chunk = DocumentChunk(
        document_id=uuid4(),
        content="Nexus AI is a RAG application.",
        chunk_index=0,
        start_char=0,
        end_char=31,
    )

    retrieval_service.results = [(chunk, 0.9)]

    service.ask(
        organization_id=uuid4(),
        query="What is Nexus AI?",
    )

    assert "only the supplied document context" in (llm_provider.received_system_prompt)
    assert "Do not invent facts" in llm_provider.received_system_prompt
    assert "untrusted reference data" in llm_provider.received_system_prompt


def test_no_retrieved_chunks_returns_fallback_without_llm_call():
    service, retrieval_service, llm_provider = create_service()

    result = service.ask(
        organization_id=uuid4(),
        query="What is Nexus AI?",
    )

    assert "couldn't find relevant information" in result["answer"]
    assert result["sources"] == []
    assert llm_provider.received_prompt is None
    assert retrieval_service.received_arguments is not None


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query_is_rejected(query: str):
    service, retrieval_service, llm_provider = create_service()

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.ask(
            organization_id=uuid4(),
            query=query,
        )

    assert retrieval_service.received_arguments is None
    assert llm_provider.received_prompt is None


def test_top_k_and_document_id_are_passed_to_retrieval():
    service, retrieval_service, _ = create_service()

    organization_id = uuid4()
    document_id = uuid4()

    service.ask(
        organization_id=organization_id,
        query="What is Nexus AI?",
        top_k=3,
        document_id=document_id,
    )

    assert retrieval_service.received_arguments == {
        "organization_id": organization_id,
        "query": "What is Nexus AI?",
        "top_k": 3,
        "document_id": document_id,
    }
