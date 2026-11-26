"""RAG API request and response schemas."""

from uuid import UUID

from pydantic import Field

from nexus_ai.models import APIResponse, NexusAIModel


class RAGQueryRequest(NexusAIModel):
    """Request to generate an answer using document context."""

    query: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: UUID | None = None


class RAGSource(NexusAIModel):
    """A source chunk used to generate an answer."""

    chunk_id: UUID
    document_id: UUID
    content: str
    chunk_index: int
    similarity_score: float


class RAGQueryResponseData(NexusAIModel):
    """Generated answer and its source references."""

    query: str
    answer: str
    sources: list[RAGSource]


RAGQueryResponse = APIResponse[RAGQueryResponseData]
