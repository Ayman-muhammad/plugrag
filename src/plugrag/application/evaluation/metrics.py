
"""Pure retrieval evaluation metrics.

This module contains deterministic implementations of standard information
retrieval metrics. It has no dependency on vector stores, embedding models,
or external evaluation frameworks.

All metrics operate on chunk IDs, keeping evaluation independent of the
retrieval implementation.
"""

from collections.abc import Collection, Sequence


def _validate_k(k: int) -> None:
    """Validate the requested evaluation cutoff."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")


def _validate_chunk_ids(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
) -> None:
    """Validate retrieved and relevant chunk identifiers."""
    if isinstance(retrieved_chunk_ids, (str, bytes)):
        raise TypeError("retrieved_chunk_ids must be a sequence of chunk IDs.")

    if not isinstance(retrieved_chunk_ids, Sequence):
        raise TypeError("retrieved_chunk_ids must be a sequence.")

    if isinstance(relevant_chunk_ids, (str, bytes)):
        raise TypeError("relevant_chunk_ids must be a collection of chunk IDs.")

    if not isinstance(relevant_chunk_ids, Collection):
        raise TypeError("relevant_chunk_ids must be a collection.")

    if not relevant_chunk_ids:
        raise ValueError("At least one relevant chunk ID is required.")

    for chunk_id in retrieved_chunk_ids:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Retrieved chunk IDs must be non-empty strings.")

    for chunk_id in relevant_chunk_ids:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Relevant chunk IDs must be non-empty strings.")

    if len(set(retrieved_chunk_ids)) != len(retrieved_chunk_ids):
        raise ValueError("Retrieved chunk IDs must be unique.")

    if len(set(relevant_chunk_ids)) != len(relevant_chunk_ids):
        raise ValueError("Relevant chunk IDs must be unique.")


def precision_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Precision@K.

    Precision@K is the fraction of the top K result positions that contain
    relevant chunks.

    The denominator is always K, including when fewer than K results are
    returned. Missing result positions are therefore treated as non-relevant.

    Args:
        retrieved_chunk_ids: Chunk IDs ordered from highest to lowest rank.
        relevant_chunk_ids: Ground-truth relevant chunk IDs.
        k: Evaluation cutoff; must be a positive integer.

    Returns:
        A value between 0.0 and 1.0.
    """
    _validate_k(k)
    _validate_chunk_ids(retrieved_chunk_ids, relevant_chunk_ids)

    retrieved_at_k = retrieved_chunk_ids[:k]
    relevant = set(relevant_chunk_ids)

    relevant_count = sum(
        chunk_id in relevant for chunk_id in retrieved_at_k
    )

    return relevant_count / k


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Recall@K.

    Recall@K measures the fraction of all known relevant chunks found in the
    top K retrieved results.

    Args:
        retrieved_chunk_ids: Chunk IDs ordered from highest to lowest rank.
        relevant_chunk_ids: Ground-truth relevant chunk IDs.
        k: Evaluation cutoff; must be a positive integer.

    Returns:
        A value between 0.0 and 1.0.
    """
    _validate_k(k)
    _validate_chunk_ids(retrieved_chunk_ids, relevant_chunk_ids)

    retrieved_at_k = set(retrieved_chunk_ids[:k])
    relevant = set(relevant_chunk_ids)

    return len(retrieved_at_k & relevant) / len(relevant)


def reciprocal_rank_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate the reciprocal rank of the first relevant result at K.

    The reciprocal rank is 1/rank, where rank is the one-based position of
    the first relevant result. If no relevant result appears in the top K,
    the score is zero.

    Args:
        retrieved_chunk_ids: Chunk IDs ordered from highest to lowest rank.
        relevant_chunk_ids: Ground-truth relevant chunk IDs.
        k: Evaluation cutoff; must be a positive integer.

    Returns:
        A value between 0.0 and 1.0.
    """
    _validate_k(k)
    _validate_chunk_ids(retrieved_chunk_ids, relevant_chunk_ids)

    relevant = set(relevant_chunk_ids)

    for rank, chunk_id in enumerate(retrieved_chunk_ids[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0
