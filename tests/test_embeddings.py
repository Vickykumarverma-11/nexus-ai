"""Tests for the OpenAI embedding provider."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from nexus_ai.services.embeddings import OpenAIEmbeddingProvider
from nexus_ai.settings import Settings


@pytest.fixture
def settings() -> Settings:
    """Return test settings with a fake API key."""
    return Settings(
        openai_api_key=SecretStr("test-api-key"),
        embedding_model="text-embedding-3-small",
        embedding_dimensions=3,
        embedding_batch_size=2,
        environment="test",
    )


@pytest.fixture
def mock_client() -> Mock:
    """Return a mock OpenAI client."""
    return Mock()


def make_response(embeddings: list[list[float]]) -> SimpleNamespace:
    """Build a mock response with indexed embeddings."""
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=embedding)
            for index, embedding in enumerate(embeddings)
        ]
    )


def test_embed_returns_embedding(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = make_response([[0.1, 0.2, 0.3]])
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    result = provider.embed("Nexus AI")

    assert result == [0.1, 0.2, 0.3]
    mock_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input="Nexus AI",
        dimensions=settings.embedding_dimensions,
    )


def test_embed_batch_returns_embeddings_in_input_order(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.4, 0.5, 0.6]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3]),
        ]
    )
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    result = provider.embed_batch(["First text", "Second text"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


def test_embed_rejects_blank_text(
    settings: Settings,
    mock_client: Mock,
) -> None:
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Text must not be empty"):
        provider.embed("   ")

    mock_client.embeddings.create.assert_not_called()


def test_embed_batch_returns_empty_list_for_empty_input(
    settings: Settings,
    mock_client: Mock,
) -> None:
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    assert provider.embed_batch([]) == []
    mock_client.embeddings.create.assert_not_called()


def test_embed_batch_rejects_blank_text(
    settings: Settings,
    mock_client: Mock,
) -> None:
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="All texts must be non-empty"):
        provider.embed_batch(["Valid text", "  "])

    mock_client.embeddings.create.assert_not_called()


def test_provider_requires_api_key_without_injected_client() -> None:
    settings = Settings(
        openai_api_key=None,
        environment="test",
    )

    with pytest.raises(ValueError, match="NEXUS_OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(settings)


def test_embed_batch_rejects_response_count_mismatch(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = make_response([[0.1, 0.2]])
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="response count"):
        provider.embed_batch(["First text", "Second text"])


def test_embed_batch_rejects_duplicate_indexes(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
            SimpleNamespace(index=0, embedding=[0.3, 0.4]),
        ]
    )
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Duplicate"):
        provider.embed_batch(["First text", "Second text"])


def test_embed_batch_rejects_invalid_indexes(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
            SimpleNamespace(index=2, embedding=[0.3, 0.4]),
        ]
    )
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="missing or out of range"):
        provider.embed_batch(["First text", "Second text"])


def test_embed_batch_rejects_inconsistent_dimensions(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3]),
            SimpleNamespace(index=1, embedding=[0.4, 0.5, 0.6, 0.7]),
        ]
    )
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        provider.embed_batch(["first", "second"])


def test_embed_rejects_unexpected_dimensions(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = make_response([[0.1, 0.2]])
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        provider.embed("Nexus AI")


def test_embed_batch_rejects_unexpected_dimensions(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.return_value = make_response([[0.1, 0.2], [0.3, 0.4]])
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        provider.embed_batch(["First text", "Second text"])


def test_embed_batch_splits_texts_into_batches(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.side_effect = [
        make_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        make_response([[0.7, 0.8, 0.9]]),
    ]
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    result = provider.embed_batch(["First text", "Second text", "Third text"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    assert mock_client.embeddings.create.call_count == 2
    assert mock_client.embeddings.create.call_args_list[0].kwargs["input"] == [
        "First text",
        "Second text",
    ]
    assert mock_client.embeddings.create.call_args_list[1].kwargs["input"] == [
        "Third text",
    ]


def test_embed_batch_preserves_order_across_batches(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.side_effect = [
        SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.4, 0.5, 0.6]),
                SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3]),
            ]
        ),
        make_response([[0.7, 0.8, 0.9]]),
    ]
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    result = provider.embed_batch(["First text", "Second text", "Third text"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]


def test_embed_batch_stops_when_a_batch_fails(
    settings: Settings,
    mock_client: Mock,
) -> None:
    mock_client.embeddings.create.side_effect = [
        make_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        RuntimeError("Embedding API unavailable"),
    ]
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(RuntimeError, match="Embedding API unavailable"):
        provider.embed_batch(
            ["First text", "Second text", "Third text", "Fourth text", "Fifth text"]
        )

    assert mock_client.embeddings.create.call_count == 2


def test_embed_logs_api_failure_without_exposing_text(
    settings: Settings,
    mock_client: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "private document content"
    mock_client.embeddings.create.side_effect = RuntimeError("API unavailable")
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(RuntimeError, match="API unavailable"):
        provider.embed(secret_text)

    assert "Embedding API request failed" in caplog.text
    assert "operation=single" in caplog.text
    assert secret_text not in caplog.text


def test_embed_batch_logs_api_failure_without_exposing_text(
    settings: Settings,
    mock_client: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "confidential document content"
    mock_client.embeddings.create.side_effect = RuntimeError("API unavailable")
    provider = OpenAIEmbeddingProvider(settings, mock_client)

    with pytest.raises(RuntimeError, match="API unavailable"):
        provider.embed_batch([secret_text])

    assert "Embedding API request failed" in caplog.text
    assert "operation=batch" in caplog.text
    assert secret_text not in caplog.text
