"""Tests for embedding vector validation."""

import math

import pytest

from nexus_ai.services.embedding_validation import (
    validate_embedding,
    validate_embeddings,
)


def test_validate_embedding_returns_float_list() -> None:
    assert validate_embedding([1, 2.5, -0.3]) == [1.0, 2.5, -0.3]


def test_validate_embedding_rejects_empty_vector() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_embedding([])


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_validate_embedding_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        validate_embedding([0.1, value])


@pytest.mark.parametrize("value", ["0.5", None, True])
def test_validate_embedding_rejects_non_numeric_values(value: object) -> None:
    with pytest.raises(ValueError, match="must be numeric"):
        validate_embedding([value])  # type: ignore[list-item]


def test_validate_embedding_checks_expected_dimensions() -> None:
    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        validate_embedding([0.1, 0.2], expected_dimensions=3)


def test_validate_embedding_accepts_matching_dimensions() -> None:
    result = validate_embedding([0.1, 0.2, 0.3], expected_dimensions=3)

    assert len(result) == 3
    assert all(math.isfinite(value) for value in result)


def test_validate_embeddings_accepts_consistent_dimensions() -> None:
    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    assert validate_embeddings(embeddings) == embeddings


def test_validate_embeddings_rejects_inconsistent_dimensions() -> None:
    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5],
    ]

    with pytest.raises(ValueError, match="same dimensions"):
        validate_embeddings(embeddings)


def test_validate_embeddings_checks_expected_dimensions() -> None:
    embeddings = [[0.1, 0.2], [0.3, 0.4]]

    with pytest.raises(ValueError, match="Expected 3 dimensions"):
        validate_embeddings(embeddings, expected_dimensions=3)


def test_validate_embeddings_returns_empty_list() -> None:
    assert validate_embeddings([]) == []
