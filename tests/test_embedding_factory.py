"""Tests for embedding provider selection."""

import pytest

from nexus_ai.services.embeddings import get_embedding_provider
from nexus_ai.services.ollama_embeddings import OllamaEmbeddingProvider
from nexus_ai.settings import Settings


def test_factory_returns_ollama_provider() -> None:
    settings = Settings(
        embedding_provider="ollama",
        environment="test",
        _env_file=None,
    )

    provider = get_embedding_provider(settings)

    assert isinstance(provider, OllamaEmbeddingProvider)

    provider.close()


def test_factory_returns_openai_provider() -> None:
    settings = Settings(
        embedding_provider="openai",
        environment="test",
        _env_file=None,
    )

    with pytest.raises(ValueError, match="NEXUS_OPENAI_API_KEY"):
        get_embedding_provider(settings)


def test_factory_uses_default_settings_when_not_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        embedding_provider="ollama",
        environment="test",
        _env_file=None,
    )

    monkeypatch.setattr(
        "nexus_ai.services.embeddings.get_settings",
        lambda: settings,
    )

    provider = get_embedding_provider()

    assert isinstance(provider, OllamaEmbeddingProvider)

    provider.close()
