"""Integration tests for RAG API endpoints."""

from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient


class FakeDocumentRAGService:
    """Fake RAG service for API tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.result = {
            "answer": "Nexus AI uses nomic-embed-text.",
            "sources": [],
        }
        self.error: Exception | None = None

    def ask(
        self,
        organization_id: UUID,
        query: str,
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> dict:
        """Capture arguments and return a configured answer."""
        self.calls.append(
            {
                "organization_id": organization_id,
                "query": query,
                "top_k": top_k,
                "document_id": document_id,
            }
        )

        if self.error is not None:
            raise self.error

        return self.result


@pytest.fixture
def rag_service() -> FakeDocumentRAGService:
    """Provide an isolated fake RAG service."""
    return FakeDocumentRAGService()


@pytest.fixture
def client(
    rag_service: FakeDocumentRAGService,
    create_test_client,
) -> TestClient:
    """Create a test client with an injected RAG service."""

    class EmptyRepository:
        pass

    with create_test_client(
        document_repository=EmptyRepository(),
        document_rag_service=rag_service,
    ) as test_client:
        yield test_client


def test_ask_returns_generated_answer_and_sources(
    client: TestClient,
    rag_service: FakeDocumentRAGService,
    make_auth_headers,
) -> None:
    organization_id = uuid4()
    document_id = uuid4()
    chunk_id = uuid4()

    rag_service.result = {
        "answer": "Nexus AI uses nomic-embed-text.",
        "sources": [
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "content": "Nexus AI uses nomic-embed-text for embeddings.",
                "chunk_index": 0,
                "similarity_score": 0.92,
            }
        ],
    }

    response = client.post(
        "/api/v1/rag/ask",
        headers=make_auth_headers(organization_id),
        json={"query": "Which embedding model does Nexus AI use?"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["message"] == "Success"
    assert body["data"]["answer"] == ("Nexus AI uses nomic-embed-text.")
    assert body["data"]["query"] == ("Which embedding model does Nexus AI use?")

    source = body["data"]["sources"][0]
    assert source["chunk_id"] == str(chunk_id)
    assert source["document_id"] == str(document_id)
    assert source["similarity_score"] == pytest.approx(0.92)

    assert rag_service.calls[0]["organization_id"] == organization_id


def test_ask_passes_top_k_and_document_filter(
    client: TestClient,
    rag_service: FakeDocumentRAGService,
    make_auth_headers,
) -> None:
    organization_id = uuid4()
    document_id = uuid4()

    response = client.post(
        "/api/v1/rag/ask",
        headers=make_auth_headers(organization_id),
        json={
            "query": "Find relevant information",
            "top_k": 3,
            "document_id": str(document_id),
        },
    )

    assert response.status_code == 200
    assert rag_service.calls[0]["top_k"] == 3
    assert rag_service.calls[0]["document_id"] == document_id


def test_ask_handles_empty_sources(
    client: TestClient,
    rag_service: FakeDocumentRAGService,
    make_auth_headers,
) -> None:
    rag_service.result = {
        "answer": ("I couldn't find relevant information in the available documents."),
        "sources": [],
    }

    response = client.post(
        "/api/v1/rag/ask",
        headers=make_auth_headers(),
        json={"query": "What is an unknown topic?"},
    )

    assert response.status_code == 200
    assert response.json()["data"]["sources"] == []


@pytest.mark.parametrize("query", ["", "   "])
def test_ask_rejects_empty_query(
    client: TestClient,
    query: str,
    make_auth_headers,
) -> None:
    response = client.post(
        "/api/v1/rag/ask",
        headers=make_auth_headers(),
        json={"query": query},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, 51, -1])
def test_ask_rejects_invalid_top_k(
    client: TestClient,
    top_k: int,
    make_auth_headers,
) -> None:
    response = client.post(
        "/api/v1/rag/ask",
        headers=make_auth_headers(),
        json={"query": "test query", "top_k": top_k},
    )

    assert response.status_code == 422


def test_ask_requires_authentication(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/rag/ask",
        json={"query": "test query"},
    )

    assert response.status_code == 401


def test_ask_returns_503_when_service_unavailable(
    create_test_client,
    make_auth_headers,
) -> None:
    class EmptyRepository:
        pass

    with create_test_client(
        document_repository=EmptyRepository(),
    ) as client:
        response = client.post(
            "/api/v1/rag/ask",
            headers=make_auth_headers(),
            json={"query": "test query"},
        )

    assert response.status_code == 503
