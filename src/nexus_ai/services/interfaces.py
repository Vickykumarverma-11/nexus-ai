"""Typed interfaces for Nexus AI application services."""

from pathlib import Path
from typing import Protocol
from uuid import UUID

from nexus_ai.models import DocumentMetadata


class DocumentStorage(Protocol):
    """Contract for storing and retrieving document files."""

    def save(
        self,
        source: Path,
        document: DocumentMetadata,
    ) -> Path:
        """Save a document and return its stored location."""
        ...

    def get_path(self, document_id: UUID) -> Path | None:
        """Return a stored document path, or None if not found."""
        ...

    def delete(self, document_id: UUID) -> bool:
        """Delete a stored document; return whether it existed."""
        ...
