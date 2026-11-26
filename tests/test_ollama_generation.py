"""Tests for the Ollama generation provider."""

import httpx
import pytest

from nexus_ai.services.ollama_generation import OllamaGenerationProvider
from nexus_ai.settings import Settings


@pytest.fixture
def settings() -> Settings:
    """Provide isolated generation settings."""
    return Settings(
        ollama_base_url="http://ollama.test",
        ollama_generation_model="qwen2.5:3b",
        generation_timeout_seconds=120,
        generation_temperature=0.2,
        generation_max_tokens=1024,
    )


def create_provider(
    settings: Settings,
    handler,
) -> tuple[OllamaGenerationProvider, httpx.Client]:
    """Create a provider with a mocked HTTP transport."""
    transport = httpx.MockTransport(handler)
    client = httpx.Client(
        base_url=settings.ollama_base_url,
        transport=transport,
    )
    return OllamaGenerationProvider(settings=settings, client=client), client


def test_generate_returns_model_response(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = __import__("json").loads(request.content)
        assert payload["model"] == "qwen2.5:3b"
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "What is RAG?"}]
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["num_predict"] == 1024

        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "RAG combines retrieval and generation.",
                }
            },
        )

    provider, client = create_provider(settings, handler)

    try:
        result = provider.generate("What is RAG?")
        assert result == "RAG combines retrieval and generation."
    finally:
        provider.close()
        client.close()


def test_generate_includes_system_prompt(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content)
        assert payload["messages"] == [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "What is RAG?"},
        ]
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "RAG answer."}},
        )

    provider, client = create_provider(settings, handler)

    try:
        assert (
            provider.generate(
                "What is RAG?",
                system_prompt="Answer concisely.",
            )
            == "RAG answer."
        )
    finally:
        provider.close()
        client.close()


@pytest.mark.parametrize("prompt", ["", "   ", "\n"])
def test_generate_rejects_empty_prompt(
    settings: Settings,
    prompt: str,
) -> None:
    provider = OllamaGenerationProvider(settings=settings)

    with pytest.raises(ValueError, match="Prompt must not be empty"):
        provider.generate(prompt)


def test_generate_rejects_empty_system_prompt(settings: Settings) -> None:
    provider = OllamaGenerationProvider(settings=settings)

    with pytest.raises(ValueError, match="System prompt must not be empty"):
        provider.generate("Question", system_prompt="   ")


def test_generate_raises_for_http_error(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "Internal server error"})

    provider, client = create_provider(settings, handler)

    try:
        with pytest.raises(httpx.HTTPStatusError):
            provider.generate("Question")
    finally:
        provider.close()
        client.close()


def test_generate_rejects_missing_message(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    provider, client = create_provider(settings, handler)

    try:
        with pytest.raises(ValueError, match="message object"):
            provider.generate("Question")
    finally:
        provider.close()
        client.close()


def test_generate_rejects_empty_response(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "   "}},
        )

    provider, client = create_provider(settings, handler)

    try:
        with pytest.raises(ValueError, match="non-empty content"):
            provider.generate("Question")
    finally:
        provider.close()
        client.close()


def test_close_does_not_close_injected_client(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Answer"}},
        )

    provider, client = create_provider(settings, handler)

    provider.close()

    assert not client.is_closed
    client.close()
