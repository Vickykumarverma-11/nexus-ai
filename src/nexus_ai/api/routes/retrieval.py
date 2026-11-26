"""Semantic document retrieval endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from nexus_ai.api.dependencies import (
    OrganizationDependency,
    get_document_retrieval_service,
)
from nexus_ai.api.schemas.retrieval import (
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    RetrievalSearchResponseData,
    RetrievedChunk,
)
from nexus_ai.services.document_retrieval import DocumentRetrievalService

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])

RetrievalDependency = Annotated[
    DocumentRetrievalService,
    Depends(get_document_retrieval_service),
]


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search relevant document chunks",
)
def search_documents(
    request: RetrievalSearchRequest,
    organization_id: OrganizationDependency,
    retrieval_service: RetrievalDependency,
) -> RetrievalSearchResponse:
    """Retrieve relevant document chunks for an organization."""
    try:
        results = retrieval_service.search(
            organization_id=organization_id,
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    retrieved_chunks = [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            metadata=chunk.metadata,
            similarity_score=score,
        )
        for chunk, score in results
    ]

    return RetrievalSearchResponse(
        data=RetrievalSearchResponseData(
            query=request.query,
            results=retrieved_chunks,
        ),
    )
