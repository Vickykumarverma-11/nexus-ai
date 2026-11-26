"""Integration tests for document retrieval endpoints."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from nexus_ai.exceptions import (
    DocumentConflictError,
    DocumentProcessingError,
)
from nexus_ai.models import DocumentMetadata


class FakeDocumentRepository:
    """In-memory tenant-scoped document repository for API tests."""

    def __init__(self) -> None:
        self.documents: dict[UUID, DocumentMetadata] = {}

    def get_by_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> DocumentMetadata | None:
        document = self.documents.get(document_id)

        if document is None or document.organization_id != organization_id:
            return None

        return document

    def list_by_organization(
        self,
        organization_id: UUID,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[DocumentMetadata], int]:
        documents = [
            document
            for document in self.documents.values()
            if document.organization_id == organization_id
        ]

        documents.sort(
            key=lambda document: (
                document.created_at,
                str(document.document_id),
            ),
            reverse=True,
        )

        total_items = len(documents)
        return documents[offset : offset + limit], total_items


class FakeDocumentIngestionService:
    """Fake ingestion service for upload API tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.document: DocumentMetadata | None = None
        self.error: Exception | None = None

    def ingest(
        self,
        source_path: Path,
        organization_id: UUID,
        mime_type: str,
        source: str | None = None,
    ) -> DocumentMetadata:
        self.calls.append(
            {
                "source_path": source_path,
                "organization_id": organization_id,
                "mime_type": mime_type,
                "source": source,
                "content": source_path.read_bytes(),
            }
        )

        if self.error is not None:
            raise self.error

        if self.document is None:
            self.document = DocumentMetadata(
                organization_id=organization_id,
                filename=source_path.name,
                extension=source_path.suffix,
                mime_type=mime_type,
                size_bytes=source_path.stat().st_size,
            )

        return self.document


@pytest.fixture
def repository() -> FakeDocumentRepository:
    """Provide an isolated fake repository."""
    return FakeDocumentRepository()


@pytest.fixture
def client(
    repository: FakeDocumentRepository,
    create_test_client,
) -> TestClient:
    """Create a test client with an injected repository."""
    with create_test_client(document_repository=repository) as test_client:
        yield test_client


@pytest.fixture
def ingestion_service() -> FakeDocumentIngestionService:
    """Provide a fake document ingestion service."""
    return FakeDocumentIngestionService()


@pytest.fixture
def upload_client(
    repository: FakeDocumentRepository,
    ingestion_service: FakeDocumentIngestionService,
    create_test_client,
) -> TestClient:
    """Create a test client with an injected ingestion service."""
    with create_test_client(
        document_repository=repository,
        document_ingestion_service=ingestion_service,
    ) as test_client:
        yield test_client


def test_get_document_returns_document_metadata(
    client: TestClient,
    repository: FakeDocumentRepository,
    make_auth_headers,
) -> None:
    organization_id = uuid4()
    document = DocumentMetadata(
        organization_id=organization_id,
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )
    repository.documents[document.document_id] = document

    response = client.get(
        f"/api/v1/documents/{document.document_id}",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 200
    assert response.json()["message"] == "Success"
    assert response.json()["data"]["document_id"] == str(document.document_id)
    assert response.json()["data"]["filename"] == "report.pdf"
    assert "organization_id" not in response.json()["data"]


def test_get_document_returns_404_when_document_does_not_exist(
    client: TestClient,
    make_auth_headers,
) -> None:
    response = client.get(
        f"/api/v1/documents/{uuid4()}",
        headers=make_auth_headers(),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_get_document_prevents_cross_tenant_access(
    client: TestClient,
    repository: FakeDocumentRepository,
    make_auth_headers,
) -> None:
    document_owner = uuid4()
    another_organization = uuid4()

    document = DocumentMetadata(
        organization_id=document_owner,
        filename="private.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )
    repository.documents[document.document_id] = document

    response = client.get(
        f"/api/v1/documents/{document.document_id}",
        headers=make_auth_headers(another_organization),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_get_document_rejects_invalid_document_id(
    client: TestClient,
    make_auth_headers,
) -> None:
    response = client.get(
        "/api/v1/documents/not-a-uuid",
        headers=make_auth_headers(),
    )

    assert response.status_code == 422


def test_get_document_requires_organization_header(
    client: TestClient,
) -> None:
    response = client.get(f"/api/v1/documents/{uuid4()}")

    assert response.status_code == 401


def test_list_documents_returns_paginated_results(
    client: TestClient,
    repository: FakeDocumentRepository,
    make_auth_headers,
) -> None:
    organization_id = uuid4()

    for index in range(3):
        document = DocumentMetadata(
            organization_id=organization_id,
            filename=f"report-{index}.pdf",
            extension=".pdf",
            mime_type="application/pdf",
            size_bytes=1024,
        )
        repository.documents[document.document_id] = document

    response = client.get(
        "/api/v1/documents?page=1&page_size=2",
        headers=make_auth_headers(organization_id),
    )

    assert response.status_code == 200

    body = response.json()
    assert len(body["data"]) == 2
    assert body["pagination"]["page"] == 1
    assert body["pagination"]["page_size"] == 2
    assert body["pagination"]["total_items"] == 3
    assert body["pagination"]["total_pages"] == 2


def test_list_documents_enforces_tenant_isolation(
    client: TestClient,
    repository: FakeDocumentRepository,
    make_auth_headers,
) -> None:
    owner_organization = uuid4()

    document = DocumentMetadata(
        organization_id=owner_organization,
        filename="private.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=1024,
    )
    repository.documents[document.document_id] = document

    response = client.get(
        "/api/v1/documents",
        headers=make_auth_headers(),
    )

    assert response.status_code == 200
    assert response.json()["data"] == []
    assert response.json()["pagination"]["total_items"] == 0


@pytest.mark.parametrize(
    ("page", "page_size"),
    [("0", "20"), ("1", "0"), ("1", "101")],
)
def test_list_documents_rejects_invalid_pagination(
    client: TestClient,
    page: str,
    page_size: str,
    make_auth_headers,
) -> None:
    response = client.get(
        f"/api/v1/documents?page={page}&page_size={page_size}",
        headers=make_auth_headers(),
    )

    assert response.status_code == 422


def test_list_documents_returns_empty_page_for_out_of_range_page(
    client: TestClient,
    repository: FakeDocumentRepository,
    make_auth_headers,
) -> None:
    response = client.get(
        "/api/v1/documents?page=5&page_size=20",
        headers=make_auth_headers(),
    )

    assert response.status_code == 200
    assert response.json()["data"] == []
    assert response.json()["pagination"]["total_items"] == 0
    assert response.json()["pagination"]["total_pages"] == 0


def test_upload_document_returns_created_response(
    upload_client: TestClient,
    ingestion_service: FakeDocumentIngestionService,
    make_auth_headers,
) -> None:
    organization_id = uuid4()

    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(organization_id),
        files={
            "file": (
                "report.txt",
                b"This is a test document.",
                "text/plain",
            )
        },
        data={"source": "manual"},
    )

    assert response.status_code == 201
    assert response.json()["data"]["filename"] == "report.txt"
    assert "organization_id" not in response.json()["data"]
    assert len(ingestion_service.calls) == 1

    call = ingestion_service.calls[0]
    assert call["organization_id"] == organization_id
    assert call["mime_type"] == "text/plain"
    assert call["source"] == "manual"
    assert call["content"] == b"This is a test document."
    assert not call["source_path"].exists()


def test_upload_document_rejects_unsupported_extension(
    upload_client: TestClient,
    make_auth_headers,
) -> None:
    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={"file": ("malware.exe", b"content", "application/octet-stream")},
    )

    assert response.status_code == 400


def test_upload_document_rejects_empty_file(
    upload_client: TestClient,
    make_auth_headers,
) -> None:
    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_document_rejects_oversized_file(
    upload_client: TestClient,
    make_auth_headers,
) -> None:
    from nexus_ai.api.routes.documents import MAX_UPLOAD_SIZE_BYTES

    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={
            "file": (
                "large.txt",
                b"x" * (MAX_UPLOAD_SIZE_BYTES + 1),
                "text/plain",
            )
        },
    )

    assert response.status_code == 413


def test_upload_document_returns_conflict_for_duplicate(
    upload_client: TestClient,
    ingestion_service: FakeDocumentIngestionService,
    make_auth_headers,
) -> None:
    ingestion_service.error = DocumentConflictError("Duplicate document.")

    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={"file": ("duplicate.txt", b"content", "text/plain")},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Duplicate document."


def test_upload_document_returns_500_on_processing_failure(
    upload_client: TestClient,
    ingestion_service: FakeDocumentIngestionService,
    make_auth_headers,
) -> None:
    ingestion_service.error = DocumentProcessingError("Processing failed.")

    response = upload_client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={"file": ("broken.txt", b"content", "text/plain")},
    )

    assert response.status_code == 500


def test_upload_document_requires_organization_header(
    upload_client: TestClient,
) -> None:
    response = upload_client.post(
        "/api/v1/documents/upload",
        files={"file": ("report.txt", b"content", "text/plain")},
    )

    assert response.status_code == 401


def test_upload_document_returns_503_without_ingestion_service(
    client: TestClient,
    make_auth_headers,
) -> None:
    response = client.post(
        "/api/v1/documents/upload",
        headers=make_auth_headers(),
        files={"file": ("report.txt", b"content", "text/plain")},
    )

    assert response.status_code == 503
