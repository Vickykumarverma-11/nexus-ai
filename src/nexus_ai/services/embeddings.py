"""OpenAI-backed embedding provider."""

import logging

from openai import OpenAI

from nexus_ai.services.embedding_validation import (
    validate_embedding,
    validate_embeddings,
)
from nexus_ai.services.interfaces import EmbeddingProvider
from nexus_ai.services.ollama_embeddings import OllamaEmbeddingProvider
from nexus_ai.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider:
    """Generate text embeddings using the OpenAI API."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        """Initialize the provider with settings and an optional client."""
        self._settings = settings or get_settings()

        if client is None:
            api_key = self._settings.openai_api_key
            if api_key is None or not api_key.get_secret_value().strip():
                raise ValueError(
                    "NEXUS_OPENAI_API_KEY must be configured to use embeddings."
                )
            client = OpenAI(
                api_key=api_key.get_secret_value(),
                timeout=self._settings.embedding_timeout_seconds,
                max_retries=self._settings.embedding_max_retries,
            )

        self._client = client

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text."""
        if not text.strip():
            raise ValueError("Text must not be empty or whitespace-only.")

        try:
            response = self._client.embeddings.create(
                model=self._settings.embedding_model,
                input=text,
                dimensions=self._settings.embedding_dimensions,
            )
        except Exception as error:
            self._log_embedding_failure("single", 1, error)
            raise

        if len(response.data) != 1:
            raise ValueError("Expected exactly one embedding in the API response.")

        return validate_embedding(
            response.data[0].embedding,
            expected_dimensions=self._settings.embedding_dimensions,
        )

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a search query."""
        if not text.strip():
            raise ValueError("Query must not be empty or whitespace-only.")

        return self.embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for multiple texts in safe batches."""
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("All texts must be non-empty.")

        batch_size = self._settings.embedding_batch_size
        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            try:
                response = self._client.embeddings.create(
                    model=self._settings.embedding_model,
                    input=batch,
                    dimensions=self._settings.embedding_dimensions,
                )
            except Exception as error:
                self._log_embedding_failure("batch", len(batch), error)
                raise
            response_data = response.data

            if len(response_data) != len(batch):
                raise ValueError(
                    "Embedding response count does not match input text count."
                )

            expected_indexes = set(range(len(batch)))
            response_indexes = [item.index for item in response_data]

            if any(
                isinstance(index, bool) or not isinstance(index, int)
                for index in response_indexes
            ):
                raise ValueError("Embedding response indexes must be integers.")

            if len(set(response_indexes)) != len(response_indexes):
                raise ValueError("Duplicate embedding response indexes.")

            if set(response_indexes) != expected_indexes:
                raise ValueError(
                    "Embedding response indexes are missing or out of range."
                )

            ordered_items = sorted(response_data, key=lambda item: item.index)

            batch_embeddings = validate_embeddings(
                [item.embedding for item in ordered_items],
                expected_dimensions=self._settings.embedding_dimensions,
            )

            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def _log_embedding_failure(
        self,
        operation: str,
        batch_size: int,
        error: Exception,
    ) -> None:
        """Log embedding API failures without exposing input content."""
        logger.exception(
            "Embedding API request failed: operation=%s batch_size=%d error_type=%s",
            operation,
            batch_size,
            type(error).__name__,
        )


def get_embedding_provider(
    settings: Settings | None = None,
) -> EmbeddingProvider:
    """Create an embedding provider based on application settings."""
    configured_settings = settings or get_settings()

    if configured_settings.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(configured_settings)

    if configured_settings.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(configured_settings)

    raise ValueError(
        f"Unsupported embedding provider: {configured_settings.embedding_provider}"
    )
