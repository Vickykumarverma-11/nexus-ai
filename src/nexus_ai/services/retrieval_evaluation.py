"""Evaluation metrics for information retrieval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    """Precision, recall, and F1-score for retrieval results."""

    precision: float
    recall: float
    f1_score: float


def evaluate_retrieval(
    retrieved_documents: list[str],
    relevant_documents: set[str],
) -> RetrievalMetrics:
    """Evaluate retrieved documents against known relevant documents."""
    if len(retrieved_documents) != len(set(retrieved_documents)):
        raise ValueError("Retrieved documents must not contain duplicates.")

    relevant_retrieved = set(retrieved_documents) & relevant_documents

    true_positives = len(relevant_retrieved)

    precision = (
        true_positives / len(retrieved_documents) if retrieved_documents else 0.0
    )

    recall = true_positives / len(relevant_documents) if relevant_documents else 0.0

    f1_score = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )

    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        f1_score=f1_score,
    )
