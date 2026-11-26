"""Tests for retrieval evaluation metrics."""

import pytest

from nexus_ai.services.retrieval_evaluation import evaluate_retrieval


def test_evaluate_retrieval_calculates_precision_recall_and_f1() -> None:
    retrieved = ["doc_1", "doc_2", "doc_5"]
    relevant = {"doc_1", "doc_2", "doc_3", "doc_4"}

    metrics = evaluate_retrieval(retrieved, relevant)

    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1_score == pytest.approx(4 / 7)


def test_evaluate_retrieval_returns_perfect_scores() -> None:
    documents = ["doc_1", "doc_2"]

    metrics = evaluate_retrieval(documents, set(documents))

    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1_score == 1.0


def test_evaluate_retrieval_returns_zero_when_nothing_retrieved() -> None:
    metrics = evaluate_retrieval([], {"doc_1", "doc_2"})

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0


def test_evaluate_retrieval_returns_zero_when_no_relevant_documents() -> None:
    metrics = evaluate_retrieval(["doc_1"], set())

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0


def test_evaluate_retrieval_returns_zero_when_no_documents_match() -> None:
    metrics = evaluate_retrieval(
        ["doc_1", "doc_2"],
        {"doc_3", "doc_4"},
    )

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0


def test_evaluate_retrieval_rejects_duplicate_documents() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        evaluate_retrieval(
            ["doc_1", "doc_1"],
            {"doc_1"},
        )
