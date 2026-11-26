"""Tests for standard API and pagination models."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from nexus_ai.models import (
    APIResponse,
    DocumentMetadata,
    PaginatedResponse,
    PaginationMetadata,
    PaginationParams,
)


def test_pagination_params_defaults() -> None:
    params = PaginationParams()

    assert params.page == 1
    assert params.page_size == 20


@pytest.mark.parametrize(
    ("page", "page_size"),
    [(0, 20), (1, 0), (1, 101)],
)
def test_pagination_params_reject_invalid_values(
    page: int,
    page_size: int,
) -> None:
    with pytest.raises(ValidationError):
        PaginationParams(page=page, page_size=page_size)


def test_pagination_metadata_has_next_page() -> None:
    metadata = PaginationMetadata(
        page=2,
        page_size=20,
        total_items=45,
        total_pages=3,
    )

    assert metadata.has_next_page is True


def test_pagination_metadata_last_page_has_no_next_page() -> None:
    metadata = PaginationMetadata(
        page=3,
        page_size=20,
        total_items=45,
        total_pages=3,
    )

    assert metadata.has_next_page is False


def test_api_response_wraps_typed_data() -> None:
    response = APIResponse[str](data="ready")

    assert response.data == "ready"
    assert response.message == "Success"


def test_paginated_response_contains_documents() -> None:
    document = DocumentMetadata(
        organization_id=uuid4(),
        filename="report.pdf",
        extension=".pdf",
        mime_type="application/pdf",
        size_bytes=100,
    )
    pagination = PaginationMetadata(
        page=1,
        page_size=20,
        total_items=1,
        total_pages=1,
    )

    response = PaginatedResponse[DocumentMetadata](
        data=[document],
        pagination=pagination,
    )

    assert len(response.data) == 1
    assert response.data[0].filename == "report.pdf"
    assert response.pagination.total_items == 1
    assert response.pagination.has_next_page is False
