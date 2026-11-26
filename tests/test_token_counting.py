import pytest
import tiktoken

from nexus_ai.services.token_counting import TiktokenCounter


def test_tiktoken_counter_returns_zero_for_empty_text() -> None:
    counter = TiktokenCounter()

    assert counter.count_tokens("") == 0


def test_tiktoken_counter_counts_tokens_using_configured_encoding() -> None:
    counter = TiktokenCounter("cl100k_base")
    encoding = tiktoken.get_encoding("cl100k_base")

    text = "Artificial intelligence"

    assert counter.count_tokens(text) == len(encoding.encode(text))


def test_tiktoken_counter_supports_custom_encoding() -> None:
    counter = TiktokenCounter("o200k_base")
    encoding = tiktoken.get_encoding("o200k_base")

    text = "Hello Nexus AI"

    assert counter.count_tokens(text) == len(encoding.encode(text))


def test_tiktoken_counter_handles_unicode_text() -> None:
    counter = TiktokenCounter()

    assert counter.count_tokens("नमस्ते दुनिया") > 0


def test_tiktoken_counter_rejects_unknown_encoding() -> None:
    with pytest.raises(ValueError, match="Unsupported tiktoken encoding"):
        TiktokenCounter("unknown_encoding")
