"""Integration tests for semantic retrieval API endpoints."""

from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from nexus_ai.models import DocumentChunk


class FakeDocumentRetrievalService:
    """Fake retrieval service for API tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.results: list[tuple[DocumentChunk, float]] = []
        self.error: Exception | None = None

    def search(
        self,
        organization_id: UUID,
        query: str,
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Capture search arguments and return configured results."""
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

        return self.results


@pytest.fixture
def retrieval_service() -> FakeDocumentRetrievalService:
    """Provide an isolated fake retrieval service."""
    return FakeDocumentRetrievalService()


@pytest.fixture
def client(
    retrieval_service: FakeDocumentRetrievalService,
    create_test_client,
) -> TestClient:
    """Create a test client with an injected retrieval service."""

    class EmptyRepository:
        pass

    with create_test_client(
        document_repository=EmptyRepository(),
        document_retrieval_service=retrieval_service,
    ) as test_client:
        yield test_client


def test_search_returns_relevant_chunks(
    client: TestClient,
    retrieval_service: FakeDocumentRetrievalService,
    make_auth_headers,
) -> None:
    organization_id = uuid4()
    document_id = uuid4()

    chunk = DocumentChunk(
        document_id=document_id,
        content="Nexus AI uses Ollama for local embeddings.",
        chunk_index=0,
        start_char=0,
        end_char=44,
        metadata={"source": "manual"},
    )
    retrieval_service.results = [(chunk, 0.92)]

    response = client.post(
        "/api/v1/retrieval/search",
        headers=make_auth_headers(organization_id),
        json={"query": "Which embedding provider is used?"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["message"] == "Success"
    assert body["data"]["query"] == "Which embedding provider is used?"
    assert len(body["data"]["results"]) == 1

    result = body["data"]["results"][0]
    assert result["chunk_id"] == str(chunk.chunk_id)
    assert result["document_id"] == str(document_id)
    assert result["content"] == chunk.content
    assert result["similarity_score"] == pytest.approx(0.92)

    assert retrieval_service.calls[0]["organization_id"] == organization_id


def test_search_passes_top_k_and_document_filter(
    client: TestClient,
    retrieval_service: FakeDocumentRetrievalService,
    make_auth_headers,
) -> None:
    organization_id = uuid4()
    document_id = uuid4()

    response = client.post(
        "/api/v1/retrieval/search",
        headers=make_auth_headers(organization_id),
        json={
            "query": "Find relevant information",
            "top_k": 3,
            "document_id": str(document_id),
        },
    )

    assert response.status_code == 200
    assert retrieval_service.calls[0]["top_k"] == 3
    assert retrieval_service.calls[0]["document_id"] == document_id


@pytest.mark.parametrize("query", ["", "   "])
def test_search_rejects_empty_query(
    client: TestClient,
    query: str,
    make_auth_headers,
) -> None:
    response = client.post(
        "/api/v1/retrieval/search",
        headers=make_auth_headers(),
        json={"query": query},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, 51, -1])
def test_search_rejects_invalid_top_k(
    client: TestClient,
    top_k: int,
    make_auth_headers,
) -> None:
    response = client.post(
        "/api/v1/retrieval/search",
        headers=make_auth_headers(),
        json={"query": "test query", "top_k": top_k},
    )

    assert response.status_code == 422


def test_search_requires_authentication(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/v1/retrieval/search",
        json={"query": "test query"},
    )

    assert response.status_code == 401


def test_search_returns_503_when_service_unavailable(
    create_test_client,
    make_auth_headers,
) -> None:
    class EmptyRepository:
        pass

    with create_test_client(
        document_repository=EmptyRepository(),
    ) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            headers=make_auth_headers(),
            json={"query": "test query"},
        )

    assert response.status_code == 503
