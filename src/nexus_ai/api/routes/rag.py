"""Retrieval augmented generation endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from nexus_ai.api.dependencies import (
    OrganizationDependency,
    get_document_rag_service,
)
from nexus_ai.api.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
    RAGQueryResponseData,
    RAGSource,
)
from nexus_ai.services.document_rag import DocumentRAGService

router = APIRouter(prefix="/rag", tags=["RAG"])

RAGServiceDependency = Annotated[
    DocumentRAGService,
    Depends(get_document_rag_service),
]


@router.post(
    "/ask",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate an answer using document context",
)
def ask_documents(
    request: RAGQueryRequest,
    organization_id: OrganizationDependency,
    rag_service: RAGServiceDependency,
) -> RAGQueryResponse:
    """Generate a grounded answer using an organization's documents."""
    try:
        result = rag_service.ask(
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

    sources = [RAGSource(**source) for source in result["sources"]]

    return RAGQueryResponse(
        data=RAGQueryResponseData(
            query=request.query,
            answer=result["answer"],
            sources=sources,
        ),
    )
