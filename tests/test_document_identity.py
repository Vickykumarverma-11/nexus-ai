"""Tests for document identity utilities."""

import pytest

from nexus_ai.services.document_identity import (
    are_documents_identical,
    normalize_sha256,
)


def test_normalize_sha256_returns_lowercase() -> None:
    assert normalize_sha256("A" * 64) == "a" * 64


def test_normalize_sha256_rejects_invalid_checksum() -> None:
    with pytest.raises(ValueError):
        normalize_sha256("invalid")


def test_normalize_sha256_rejects_incorrect_length() -> None:
    with pytest.raises(ValueError):
        normalize_sha256("a" * 63)


def test_are_documents_identical_returns_true() -> None:
    assert are_documents_identical("a" * 64, "a" * 64)


def test_are_documents_identical_returns_false() -> None:
    assert not are_documents_identical("a" * 64, "b" * 64)


def test_are_documents_identical_ignores_case() -> None:
    assert are_documents_identical("A" * 64, "a" * 64)


def test_are_documents_identical_rejects_invalid_checksum() -> None:
    with pytest.raises(ValueError):
        are_documents_identical("invalid", "a" * 64)
