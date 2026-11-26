"""Document API response schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import ConfigDict

from nexus_ai.models import APIResponse, DocumentStatus, NexusAIModel


class DocumentRead(NexusAIModel):
    """Public representation of a document."""

    model_config = ConfigDict(from_attributes=True)

    document_id: UUID
    filename: str
    extension: str
    mime_type: str
    size_bytes: int
    status: DocumentStatus
    source: str | None
    checksum_sha256: str | None
    metadata: dict
    error_message: str | None
    processed_at: datetime | None
    created_at: datetime
    updated_at: datetime


DocumentReadResponse = APIResponse[DocumentRead]
