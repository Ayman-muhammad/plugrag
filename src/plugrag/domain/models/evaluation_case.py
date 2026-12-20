
"""
Evaluation case domain model.

An EvaluationCase defines one retrieval-quality question and its
human-authored relevance judgments.

The model deliberately contains no retrieval logic. It describes what
a retrieval system should find, not how the system finds it.

Relevance judgments use chunk IDs because those are the stable identities
already used by PlugRAG's vector-storage contract.
"""

import math
from dataclasses import dataclass

from plugrag.domain.models.vector_search_filter import VectorSearchFilter


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """
    One independently evaluated retrieval query.

    Attributes:
        case_id:
            Stable identifier for this evaluation case.
        query:
            Natural-language query sent to the retrieval system.
        relevant_chunk_ids:
            Chunk IDs judged relevant to the query by a human.
        filters:
            Optional retrieval constraints. These must match the filters
            used when the evaluation case was authored.
        min_score:
            Optional inclusive minimum similarity score passed to retrieval.

    At least one relevant chunk is required. This ensures Recall@K has a
    defined denominator. Unanswerable queries will be represented by a
    separate evaluation design in a later milestone.
    """

    case_id: str
    query: str
    relevant_chunk_ids: tuple[str, ...]
    filters: VectorSearchFilter | None = None
    min_score: float | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the evaluation case."""

        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("Evaluation case ID cannot be empty.")

        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("Evaluation query cannot be empty.")

        if not isinstance(self.relevant_chunk_ids, (list, tuple)):
            raise TypeError(
                "Relevant chunk IDs must be supplied as a list or tuple."
            )

        if not self.relevant_chunk_ids:
            raise ValueError(
                "An evaluation case must contain at least one relevant chunk ID."
            )

        normalized_ids: list[str] = []
        seen_ids: set[str] = set()

        for index, chunk_id in enumerate(self.relevant_chunk_ids):
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    f"Relevant chunk ID at index {index} cannot be empty."
                )

            normalized_id = chunk_id.strip()

            if normalized_id in seen_ids:
                raise ValueError(
                    f"Duplicate relevant chunk ID: {normalized_id!r}."
                )

            seen_ids.add(normalized_id)
            normalized_ids.append(normalized_id)

        if self.filters is not None and not isinstance(
            self.filters,
            VectorSearchFilter,
        ):
            raise TypeError(
                "Filters must be a VectorSearchFilter instance or None."
            )

        if self.min_score is not None:
            if isinstance(self.min_score, bool) or not isinstance(
                self.min_score,
                (int, float),
            ):
                raise TypeError(
                    "Minimum score must be a numeric value or None."
                )

            normalized_score = float(self.min_score)

            if not math.isfinite(normalized_score):
                raise ValueError("Minimum score must be finite.")

            object.__setattr__(self, "min_score", normalized_score)

        object.__setattr__(self, "case_id", self.case_id.strip())
        object.__setattr__(self, "query", self.query.strip())
        object.__setattr__(self, "relevant_chunk_ids", tuple(normalized_ids))
