"""Retrieval API request and response schemas."""

from uuid import UUID

from pydantic import Field

from nexus_ai.models import APIResponse, NexusAIModel


class RetrievalSearchRequest(NexusAIModel):
    """Request to search relevant document chunks."""

    query: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: UUID | None = None


class RetrievedChunk(NexusAIModel):
    """A document chunk returned by semantic search."""

    chunk_id: UUID
    document_id: UUID
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict
    similarity_score: float


class RetrievalSearchResponseData(NexusAIModel):
    """Semantic search results."""

    query: str
    results: list[RetrievedChunk]


RetrievalSearchResponse = APIResponse[RetrievalSearchResponseData]
