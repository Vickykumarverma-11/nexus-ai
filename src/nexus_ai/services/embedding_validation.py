"""Validation utilities for embedding vectors."""

import math
from collections.abc import Sequence


def validate_embedding(
    embedding: Sequence[float],
    *,
    expected_dimensions: int | None = None,
) -> list[float]:
    """Validate an embedding vector and return it as a list."""
    if not embedding:
        raise ValueError("Embedding must not be empty.")

    if expected_dimensions is not None and len(embedding) != expected_dimensions:
        raise ValueError(
            f"Expected {expected_dimensions} dimensions, received {len(embedding)}."
        )

    validated: list[float] = []

    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Embedding values must be numeric.")

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError("Embedding values must be finite.")

        validated.append(numeric_value)

    return validated


def validate_embeddings(
    embeddings: Sequence[Sequence[float]],
    *,
    expected_dimensions: int | None = None,
) -> list[list[float]]:
    """Validate a batch of embeddings for consistent dimensions."""
    if not embeddings:
        return []

    validated = [
        validate_embedding(
            embedding,
            expected_dimensions=expected_dimensions,
        )
        for embedding in embeddings
    ]

    dimensions = len(validated[0])

    if any(len(embedding) != dimensions for embedding in validated):
        raise ValueError("All embeddings must have the same dimensions.")

    return validated
