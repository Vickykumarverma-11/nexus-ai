"""Tests for document text normalization and measurement utilities."""

import pytest

from nexus_ai.text_utils import (
    count_characters,
    count_utf8_bytes,
    count_words,
    estimate_token_count,
    normalize_text,
)


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("  Hello   world  ", "Hello world"),
        ("Hello\r\nworld\ragain", "Hello\nworld\nagain"),
        ("Hello\t\tworld", "Hello world"),
        ("Hello\n\nworld", "Hello\n\nworld"),
        ("\n  Hello  \n\n  world  \n", "Hello\n\nworld"),
        ("", ""),
        ("   \n\t  ", ""),
        ("cafe\u0301", "café"),
    ],
)
def test_normalize_text(raw_text: str, expected: str) -> None:
    assert normalize_text(raw_text) == expected


def test_normalize_text_removes_control_characters() -> None:
    assert normalize_text("Hello\x00world\x07!") == "Helloworld!"


def test_normalize_text_preserves_unicode() -> None:
    assert normalize_text("नमस्ते 世界 café") == "नमस्ते 世界 café"


def test_count_characters() -> None:
    assert count_characters("Nexus AI") == 8
    assert count_characters("नमस्ते") == 6
    assert count_characters("") == 0


def test_count_words() -> None:
    assert count_words("  Nexus   AI\nplatform  ") == 3
    assert count_words("") == 0
    assert count_words("   \n\t") == 0


def test_count_utf8_bytes() -> None:
    assert count_utf8_bytes("AI") == 2
    assert count_utf8_bytes("é") == 2
    assert count_utf8_bytes("नमस्ते") == len("नमस्ते".encode())
    assert count_utf8_bytes("") == 0


def test_estimate_token_count() -> None:
    assert estimate_token_count("") == 0
    assert estimate_token_count("   ") == 0
    assert estimate_token_count("Nexus AI") == 2
    assert estimate_token_count("a") == 1
