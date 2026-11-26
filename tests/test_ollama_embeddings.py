"""Tests for the Ollama embedding provider."""

import json

import httpx
import pytest

from nexus_ai.services.ollama_embeddings import OllamaEmbeddingProvider
from nexus_ai.settings import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        ollama_base_url="http://localhost:11434",
        ollama_embedding_model="nomic-embed-text",
        embedding_dimensions=3,
        embedding_batch_size=2,
        embedding_timeout_seconds=5.0,
        environment="test",
    )


@pytest.fixture
def mock_client() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        inputs = payload["input"]

        if isinstance(inputs, str):
            inputs = [inputs]

        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3] for _ in inputs]},
        )

    return httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )


def test_embed_returns_embedding(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    result = provider.embed("Nexus AI")

    assert result == [0.1, 0.2, 0.3]


def test_embed_sends_document_prefix(
    settings: Settings,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3]]},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    provider.embed("Nexus AI")

    payload = json.loads(requests[0].content)

    assert requests[0].url.path == "/api/embed"
    assert payload["model"] == "nomic-embed-text"
    assert payload["input"] == "search_document: Nexus AI"

    client.close()


def test_embed_query_sends_query_prefix(
    settings: Settings,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3]]},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    result = provider.embed_query("How does Nexus AI work?")

    payload = json.loads(requests[0].content)

    assert result == [0.1, 0.2, 0.3]
    assert payload["input"] == "search_query: How does Nexus AI work?"

    client.close()


def test_embed_batch_returns_embeddings(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    result = provider.embed_batch(["First", "Second"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.1, 0.2, 0.3],
    ]


def test_embed_batch_sends_document_prefixes(
    settings: Settings,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                ]
            },
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    provider.embed_batch(["First", "Second"])

    payload = json.loads(requests[0].content)

    assert payload["input"] == [
        "search_document: First",
        "search_document: Second",
    ]

    client.close()


def test_embed_batch_splits_into_batches(
    settings: Settings,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        inputs = payload["input"]

        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3] for _ in inputs]},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    result = provider.embed_batch(["First", "Second", "Third"])

    assert len(result) == 3
    assert len(requests) == 2

    first_batch = json.loads(requests[0].content)["input"]
    second_batch = json.loads(requests[1].content)["input"]

    assert len(first_batch) == 2
    assert len(second_batch) == 1

    client.close()


def test_embed_batch_returns_empty_list(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    assert provider.embed_batch([]) == []


def test_embed_rejects_blank_text(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Text must not be empty"):
        provider.embed("   ")


def test_embed_query_rejects_blank_text(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="Query must not be empty"):
        provider.embed_query("   ")


def test_embed_batch_rejects_blank_text(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    with pytest.raises(ValueError, match="All texts must be non-empty"):
        provider.embed_batch(["Valid", "   "])


def test_embed_rejects_invalid_dimensions(
    settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2]]},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        provider.embed("Nexus AI")

    client.close()


def test_embed_batch_rejects_response_count_mismatch(
    settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3]]},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    with pytest.raises(ValueError, match="response count"):
        provider.embed_batch(["First", "Second"])

    client.close()


def test_embed_propagates_http_errors(
    settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal server error")

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://localhost:11434",
    )
    provider = OllamaEmbeddingProvider(settings, client)

    with pytest.raises(httpx.HTTPStatusError):
        provider.embed("Nexus AI")

    client.close()


def test_close_closes_owned_client(
    settings: Settings,
) -> None:
    provider = OllamaEmbeddingProvider(settings)

    provider.close()

    assert provider._client.is_closed is True


def test_close_does_not_close_injected_client(
    settings: Settings,
    mock_client: httpx.Client,
) -> None:
    provider = OllamaEmbeddingProvider(settings, mock_client)

    provider.close()

    assert mock_client.is_closed is False
