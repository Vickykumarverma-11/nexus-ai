"""Ollama-backed language model generation provider."""

import logging

import httpx

from nexus_ai.services.interfaces import LLMProvider
from nexus_ai.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class OllamaGenerationProvider(LLMProvider):
    """Generate text responses using a local Ollama model."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Initialize the provider with settings and an optional client."""
        self._settings = settings or get_settings()
        self._client = client or httpx.Client(
            base_url=self._settings.ollama_base_url,
            timeout=self._settings.generation_timeout_seconds,
        )
        self._owns_client = client is None

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> str:
        """Generate a response using the configured Ollama model."""
        if not prompt.strip():
            raise ValueError("Prompt must not be empty or whitespace-only.")

        messages: list[dict[str, str]] = []

        if system_prompt is not None:
            if not system_prompt.strip():
                raise ValueError("System prompt must not be empty or whitespace-only.")
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        try:
            response = self._client.post(
                "/api/chat",
                json={
                    "model": self._settings.ollama_generation_model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": self._settings.generation_temperature,
                        "num_predict": self._settings.generation_max_tokens,
                    },
                },
            )
            response.raise_for_status()
            response_data = response.json()

        except Exception as error:
            logger.exception(
                "Ollama generation request failed: error_type=%s",
                type(error).__name__,
            )
            raise

        message = response_data.get("message")

        if not isinstance(message, dict):
            raise ValueError("Ollama response must contain a message object.")

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama response must contain non-empty content.")

        return content.strip()

    def close(self) -> None:
        """Close the HTTP client when owned by this provider."""
        if self._owns_client:
            self._client.close()
