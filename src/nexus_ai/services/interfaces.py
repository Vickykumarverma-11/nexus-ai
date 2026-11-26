"""Typed interfaces for Nexus AI application services."""

from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID

from nexus_ai.models import (
    DocumentChunk,
    DocumentMetadata,
    OrganizationMembership,
    UserIdentity,
)


class TokenCounter(Protocol):
    """Contract for counting tokens in text."""

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the supplied text."""
        ...


class OffsetAwareTokenCounter(TokenCounter, Protocol):
    """Contract for token counting with character offset information."""

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[int]]:
        """Return token IDs and their character offsets."""
        ...


class DocumentStorage(Protocol):
    """Contract for storing and retrieving document files."""

    def save(
        self,
        source: Path,
        document: DocumentMetadata,
    ) -> Path:
        """Save a document and return its stored location."""
        ...

    def get_path(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> Path | None:
        """Return a document path within the specified organization."""
        ...

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Delete an organization's document; return whether it existed."""
        ...


class DocumentRepository(Protocol):
    """Contract for managing document metadata records."""

    def find_by_checksum(
        self,
        organization_id: UUID,
        checksum_sha256: str,
    ) -> DocumentMetadata | None:
        """Find a document by checksum within an organization."""
        ...

    def get_by_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> DocumentMetadata | None:
        """Retrieve an organization's document by its ID."""
        ...

    def list_by_organization(
        self,
        organization_id: UUID,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[DocumentMetadata], int]:
        """List an organization's documents and return the total count."""
        ...

    def save(self, document: DocumentMetadata) -> DocumentMetadata:
        """Persist document metadata and return the saved record."""
        ...

    def mark_deletion_pending(
        self,
        organization_id: UUID,
        document_id: UUID,
        requested_at: datetime,
    ) -> DocumentMetadata | None:
        """Mark a document as pending deletion."""

    def mark_deletion_failed(
        self,
        organization_id: UUID,
        document_id: UUID,
        error_message: str,
    ) -> DocumentMetadata | None:
        """Record a failed deletion attempt."""

    def claim_deletion(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
    ) -> bool:
        """Atomically claim one document for deletion."""

    def claim_pending_deletions(
        self,
        *,
        claim_token: UUID,
        claimed_at: datetime,
        expires_at: datetime,
        limit: int,
    ) -> list[DocumentMetadata]:
        """Atomically claim a batch of pending deletions."""

    def delete_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
    ) -> bool:
        """Delete metadata only when the claim is still owned."""

    def mark_deletion_failed_claimed(
        self,
        organization_id: UUID,
        document_id: UUID,
        *,
        claim_token: UUID,
        error_message: str,
    ) -> bool:
        """Record failure only when the claim is still owned."""

    def list_pending_deletions(
        self,
        *,
        limit: int,
    ) -> list[DocumentMetadata]:
        """List documents awaiting deletion or requiring retry."""

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Delete an organization's document metadata record."""
        ...


class MembershipRepository(Protocol):
    """Contract for managing users and organization memberships."""

    def get_user(self, user_id: UUID) -> UserIdentity | None:
        """Find an application user by external identity UUID."""
        ...

    def create_user(self, user: UserIdentity) -> UserIdentity:
        """Create an application user."""
        ...

    def get_active_memberships(
        self,
        user_id: UUID,
    ) -> list[OrganizationMembership]:
        """Return memberships for active users and organizations."""
        ...

    def get_active_membership(
        self,
        user_id: UUID,
        organization_id: UUID,
    ) -> OrganizationMembership | None:
        """Find one active membership for a specific organization."""
        ...

    def get_user_by_id(self, user_id: UUID) -> UserIdentity | None:
        """Find a user, including inactive users."""
        ...

    def update_user(self, user: UserIdentity) -> UserIdentity | None:
        """Update profile fields for an existing active user."""
        ...


class EmbeddingProvider(Protocol):
    """Contract for generating text embeddings."""

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for multiple texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a search query."""
        ...


class LLMProvider(Protocol):
    """Contract for generating text using a language model."""

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> str:
        """Generate a text response from the supplied prompt."""
        ...

    def close(self) -> None:
        """Release provider resources."""
        ...


class VectorStore(Protocol):
    """Contract for storing and deleting document chunk vectors."""

    def upsert(
        self,
        organization_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks and their corresponding embeddings."""
        ...

    def delete_by_document_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        """Delete vectors belonging to an organization and document."""
        ...

    def search(
        self,
        organization_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Retrieve the most similar chunks within an organization."""
        ...
