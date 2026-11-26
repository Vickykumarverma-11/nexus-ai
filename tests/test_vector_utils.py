"""Tests for vector normalization and cosine similarity."""

import math

import pytest

from nexus_ai.services.vector_utils import (
    cosine_similarity,
    filter_by_similarity,
    normalize_vector,
)


def test_normalize_vector_returns_unit_length() -> None:
    result = normalize_vector([3.0, 4.0])

    assert result == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(value * value for value in result)) == pytest.approx(1.0)


def test_normalize_vector_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        normalize_vector([0.0, 0.0])


def test_normalize_vector_rejects_empty_vector() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_vector([])


def test_cosine_similarity_same_direction() -> None:
    assert cosine_similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)


def test_cosine_similarity_perpendicular_vectors() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors() -> None:
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="same dimensions"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_cosine_similarity_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="zero vectors"):
        cosine_similarity([0.0, 0.0], [1.0, 2.0])


def test_cosine_similarity_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        cosine_similarity([1.0, float("nan")], [1.0, 2.0])


def test_repeated_identical_embeddings_have_similarity_one() -> None:
    embedding = [0.25, 0.50, 0.75]

    first_embedding = embedding.copy()
    second_embedding = embedding.copy()

    similarity = cosine_similarity(first_embedding, second_embedding)

    assert similarity == pytest.approx(1.0)


def test_semantically_closer_vector_has_higher_similarity() -> None:
    query_embedding = [1.0, 0.0]

    relevant_embedding = [0.9, 0.1]
    unrelated_embedding = [0.0, 1.0]

    relevant_score = cosine_similarity(query_embedding, relevant_embedding)
    unrelated_score = cosine_similarity(query_embedding, unrelated_embedding)

    assert relevant_score > unrelated_score


def test_similarity_ranking_orders_vectors_correctly() -> None:
    query_embedding = [1.0, 0.0]

    candidates = {
        "unrelated": [0.0, 1.0],
        "somewhat_related": [0.7, 0.7],
        "highly_related": [0.95, 0.05],
    }

    ranked_results = sorted(
        candidates.items(),
        key=lambda item: cosine_similarity(query_embedding, item[1]),
        reverse=True,
    )

    assert [name for name, _ in ranked_results] == [
        "highly_related",
        "somewhat_related",
        "unrelated",
    ]


def test_filter_by_similarity_returns_matching_candidates() -> None:
    query = [1.0, 0.0]
    candidates = [
        ("relevant", [0.9, 0.1]),
        ("unrelated", [0.0, 1.0]),
    ]

    results = filter_by_similarity(query, candidates, threshold=0.7)

    assert len(results) == 1
    assert results[0][0] == "relevant"
    assert results[0][1] > 0.7


def test_filter_by_similarity_sorts_by_score() -> None:
    query = [1.0, 0.0]
    candidates = [
        ("low", [0.7, 0.7]),
        ("high", [0.95, 0.05]),
        ("medium", [0.9, 0.1]),
    ]

    results = filter_by_similarity(query, candidates, threshold=0.0)

    assert [item for item, _ in results] == ["high", "medium", "low"]


def test_filter_by_similarity_returns_empty_when_no_match() -> None:
    results = filter_by_similarity(
        [1.0, 0.0],
        [("unrelated", [0.0, 1.0])],
        threshold=0.8,
    )

    assert results == []


@pytest.mark.parametrize("threshold", [-1.1, 1.1, float("nan"), float("inf"), True])
def test_filter_by_similarity_rejects_invalid_threshold(
    threshold: float,
) -> None:
    with pytest.raises(ValueError, match="Threshold"):
        filter_by_similarity(
            [1.0, 0.0],
            [],
            threshold=threshold,
        )


def test_filter_by_similarity_accepts_threshold_boundaries() -> None:
    results = filter_by_similarity(
        [1.0, 0.0],
        [("match", [1.0, 0.0])],
        threshold=1.0,
    )

    assert results == [("match", pytest.approx(1.0))]
