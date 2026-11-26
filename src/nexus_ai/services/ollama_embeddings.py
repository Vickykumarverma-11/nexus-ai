"""Ollama-backed embedding provider."""

import logging

import httpx

from nexus_ai.services.embedding_validation import (
    validate_embedding,
    validate_embeddings,
)
from nexus_ai.services.interfaces import EmbeddingProvider
from nexus_ai.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Generate text embeddings using a local Ollama model."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Initialize the provider with settings and an optional client."""
        self._settings = settings or get_settings()
        self._client = client or httpx.Client(
            base_url=self._settings.ollama_base_url,
            timeout=self._settings.embedding_timeout_seconds,
        )
        self._owns_client = client is None

    def embed(self, text: str) -> list[float]:
        """Generate an embedding for a document text."""
        if not text.strip():
            raise ValueError("Text must not be empty or whitespace-only.")

        return self._request_embedding(f"search_document: {text}")

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""
        if not text.strip():
            raise ValueError("Query must not be empty or whitespace-only.")

        return self._request_embedding(f"search_query: {text}")

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate document embeddings in safe batches."""
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("All texts must be non-empty.")

        all_embeddings: list[list[float]] = []
        batch_size = self._settings.embedding_batch_size

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            prefixed_batch = [f"search_document: {text}" for text in batch]

            try:
                response = self._client.post(
                    "/api/embed",
                    json={
                        "model": self._settings.ollama_embedding_model,
                        "input": prefixed_batch,
                    },
                )
                response.raise_for_status()
                response_data = response.json()

            except Exception as error:
                logger.exception(
                    "Ollama embedding request failed: "
                    "operation=batch batch_size=%d error_type=%s",
                    len(batch),
                    type(error).__name__,
                )
                raise

            embeddings = response_data.get("embeddings")

            if not isinstance(embeddings, list):
                raise ValueError("Ollama response must contain embeddings.")

            if len(embeddings) != len(batch):
                raise ValueError(
                    "Embedding response count does not match input text count."
                )

            all_embeddings.extend(
                validate_embeddings(
                    embeddings,
                    expected_dimensions=self._settings.embedding_dimensions,
                )
            )

        return all_embeddings

    def _request_embedding(self, text: str) -> list[float]:
        """Request and validate one embedding from Ollama."""
        try:
            response = self._client.post(
                "/api/embed",
                json={
                    "model": self._settings.ollama_embedding_model,
                    "input": text,
                },
            )
            response.raise_for_status()
            response_data = response.json()

        except Exception as error:
            logger.exception(
                "Ollama embedding request failed: operation=single error_type=%s",
                type(error).__name__,
            )
            raise

        embeddings = response_data.get("embeddings")

        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Expected exactly one embedding in the Ollama response.")

        return validate_embedding(
            embeddings[0],
            expected_dimensions=self._settings.embedding_dimensions,
        )

    def close(self) -> None:
        """Close the HTTP client when owned by this provider."""
        if self._owns_client:
            self._client.close()
