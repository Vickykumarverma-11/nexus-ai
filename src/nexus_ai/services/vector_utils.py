"""Utilities for vector normalization and cosine similarity."""

import math
from collections.abc import Sequence

from nexus_ai.services.embedding_validation import validate_embedding


def normalize_vector(vector: Sequence[float]) -> list[float]:
    """Normalize a vector to unit length."""
    values = validate_embedding(vector)
    magnitude = math.sqrt(sum(value * value for value in values))

    if magnitude == 0.0:
        raise ValueError("Cannot normalize a zero vector.")

    return [value / magnitude for value in values]


def cosine_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:
    """Calculate cosine similarity between two vectors."""
    values_a = validate_embedding(vector_a)
    values_b = validate_embedding(vector_b)

    if len(values_a) != len(values_b):
        raise ValueError("Vectors must have the same dimensions.")

    dot_product = sum(a * b for a, b in zip(values_a, values_b, strict=True))
    magnitude_a = math.sqrt(sum(value * value for value in values_a))
    magnitude_b = math.sqrt(sum(value * value for value in values_b))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    return dot_product / (magnitude_a * magnitude_b)


def filter_by_similarity[T](
    query_embedding: Sequence[float],
    candidates: Sequence[tuple[T, Sequence[float]]],
    *,
    threshold: float = 0.75,
) -> list[tuple[T, float]]:
    """Filter and rank candidates by cosine similarity."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be a numeric value.")

    if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between -1.0 and 1.0.")

    results: list[tuple[T, float]] = []

    for item, embedding in candidates:
        score = cosine_similarity(query_embedding, embedding)

        if score >= threshold:
            results.append((item, score))

    return sorted(results, key=lambda result: result[1], reverse=True)
