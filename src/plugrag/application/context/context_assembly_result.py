"""
Immutable result models for RAG evidence-context assembly.

The result models preserve the distinction between:

- Evidence selected for the final context.
- Evidence excluded because its addition would exceed the budget.
- The original retrieval position of every evidence item.
- The token count of the complete rendered context.
- The identity and exactness of the token-counting implementation.

Evidence is never silently truncated or rewritten by these models.

These models belong to the application layer because they describe
the outcome of an application-level context assembly operation.
"""

from dataclasses import dataclass
from enum import Enum

from plugrag.domain.models.retrieved_evidence import RetrievedEvidence


def _validate_non_empty_string(value: object, *, field_name: str) -> None:
    """Validate a required string without modifying its original value."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def _validate_non_negative_integer(
    value: object,
    *,
    field_name: str,
) -> None:
    """Validate a non-negative integer while explicitly rejecting booleans."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer.")

    if value < 0:
        raise ValueError(f"{field_name} cannot be negative.")


def _validate_positive_integer(
    value: object,
    *,
    field_name: str,
) -> None:
    """Validate a positive integer while explicitly rejecting booleans."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer.")

    if value <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")


class EvidenceExclusionReason(str, Enum):
    """Reason why a retrieved evidence item was excluded from context."""

    EXCEEDS_BUDGET = "exceeds_budget"


@dataclass(frozen=True, slots=True)
class SelectedEvidence:
    """
    Immutable record of evidence selected for the assembled context.

    Attributes:
        evidence:
            Immutable snapshot of the retrieved evidence.

        retrieval_position:
            Zero-based position of the evidence in the original retrieval
            sequence. This position is retained even when earlier evidence
            items have been excluded.
    """

    evidence: RetrievedEvidence
    retrieval_position: int

    def __post_init__(self) -> None:
        """Validate the selected evidence and its original position."""

        if not isinstance(self.evidence, RetrievedEvidence):
            raise TypeError("evidence must be a RetrievedEvidence instance.")

        _validate_non_negative_integer(
            self.retrieval_position,
            field_name="retrieval_position",
        )


@dataclass(frozen=True, slots=True)
class ExcludedEvidence:
    """
    Immutable record of one evidence item excluded during context assembly.

    Attributes:
        chunk_id:
            Identifier of the retrieved evidence item.

        retrieval_position:
            Zero-based position of the item in the original retrieval
            sequence. This preserves its original retrieval location.

        reason:
            Explicit reason for exclusion.

        token_count:
            Token count of the complete candidate context at the moment
            this evidence item was considered. This includes previously
            selected evidence, separators, provenance and the candidate.

    The token count can exceed the configured budget because this record
    describes a rejected candidate, not the final assembled context.
    """

    chunk_id: str
    retrieval_position: int
    reason: EvidenceExclusionReason
    token_count: int

    def __post_init__(self) -> None:
        """Validate exclusion identity, position and accounting."""

        _validate_non_empty_string(
            self.chunk_id,
            field_name="chunk_id",
        )

        _validate_non_negative_integer(
            self.retrieval_position,
            field_name="retrieval_position",
        )

        if not isinstance(self.reason, EvidenceExclusionReason):
            raise TypeError(
                "reason must be an EvidenceExclusionReason value."
            )

        _validate_non_negative_integer(
            self.token_count,
            field_name="token_count",
        )

        if (
            self.reason is EvidenceExclusionReason.EXCEEDS_BUDGET
            and self.token_count <= 0
        ):
            raise ValueError(
                "An evidence item exceeding the budget must have "
                "a positive candidate token count."
            )


@dataclass(frozen=True, slots=True)
class ContextAssemblyResult:
    """
    Immutable outcome of one evidence-context assembly operation.

    Attributes:
        context:
            Complete rendered context supplied to the generation stage.

        selected_evidence:
            Selected evidence records, each retaining its original
            retrieval position. Their tuple order must preserve retrieval
            order.

        excluded_evidence:
            Explicit records of evidence not included in the context.
            Each record retains its original retrieval position.

        token_count:
            Token count of the final complete rendered context.

        max_tokens:
            Evidence-context budget applied during assembly.

        counter_id:
            Stable identity of the token-counting implementation.

        is_exact:
            True when the token count comes from an exact tokenizer.
            False when the count is an estimate.

        retrieved_count:
            Total number of evidence items supplied to assembly.

    Invariants:
        - Every retrieved position is represented exactly once.
        - Selected and excluded evidence together cover every original
          retrieval position from zero through retrieved_count - 1.
        - Selected evidence preserves retrieval order.
        - Excluded evidence preserves retrieval order.
        - Chunk IDs are unique across both collections.
        - The final rendered context does not exceed its configured budget.

    This result deliberately does not attempt to reconstruct or validate
    rendered context contents. Rendering belongs to the assembly service.
    """

    context: str
    selected_evidence: tuple[SelectedEvidence, ...]
    excluded_evidence: tuple[ExcludedEvidence, ...]
    token_count: int
    max_tokens: int
    counter_id: str
    is_exact: bool
    retrieved_count: int

    def __post_init__(self) -> None:
        """Enforce complete retrieval accounting and token invariants."""

        if not isinstance(self.context, str):
            raise TypeError("context must be a string.")

        if not isinstance(self.selected_evidence, tuple):
            raise TypeError("selected_evidence must be a tuple.")

        if not isinstance(self.excluded_evidence, tuple):
            raise TypeError("excluded_evidence must be a tuple.")

        if any(
            not isinstance(item, SelectedEvidence)
            for item in self.selected_evidence
        ):
            raise TypeError(
                "selected_evidence must contain SelectedEvidence values."
            )

        if any(
            not isinstance(item, ExcludedEvidence)
            for item in self.excluded_evidence
        ):
            raise TypeError(
                "excluded_evidence must contain ExcludedEvidence values."
            )

        _validate_non_negative_integer(
            self.token_count,
            field_name="token_count",
        )

        _validate_positive_integer(
            self.max_tokens,
            field_name="max_tokens",
        )

        _validate_non_empty_string(
            self.counter_id,
            field_name="counter_id",
        )

        if not isinstance(self.is_exact, bool):
            raise TypeError("is_exact must be a boolean.")

        _validate_non_negative_integer(
            self.retrieved_count,
            field_name="retrieved_count",
        )

        if self.token_count > self.max_tokens:
            raise ValueError(
                "The final context token count cannot exceed max_tokens."
            )

        selected_positions = [
            item.retrieval_position for item in self.selected_evidence
        ]
        excluded_positions = [
            item.retrieval_position for item in self.excluded_evidence
        ]

        # Each collection must retain the relative order in which its
        # evidence appeared in the original retrieval result.
        if selected_positions != sorted(selected_positions):
            raise ValueError(
                "Selected evidence must preserve retrieval order."
            )

        if excluded_positions != sorted(excluded_positions):
            raise ValueError(
                "Excluded evidence must preserve retrieval order."
            )

        all_positions = selected_positions + excluded_positions

        # Validate bounds before checking complete coverage. This produces
        # a precise diagnostic when an individual position is invalid.
        if any(
            position >= self.retrieved_count
            for position in all_positions
        ):
            raise ValueError(
                "A retrieval position must be within the original "
                "retrieval sequence."
            )

        # Check duplicate positions before checking total classification
        # counts. Otherwise, a duplicate could be misreported as a count
        # mismatch and obscure the actual invariant violation.
        if len(all_positions) != len(set(all_positions)):
            raise ValueError(
                "Selected and excluded evidence must not contain "
                "duplicate retrieval positions."
            )

        # Every original position must appear exactly once. This also
        # guarantees that the number of classified items equals the
        # retrieved count, making a separate count comparison unnecessary.
        expected_positions = set(range(self.retrieved_count))

        if set(all_positions) != expected_positions:
            raise ValueError(
                "Selected and excluded evidence must account for every "
                "original retrieval position."
            )

        chunk_ids = [
            item.evidence.chunk_id for item in self.selected_evidence
        ]
        chunk_ids.extend(
            item.chunk_id for item in self.excluded_evidence
        )

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Selected and excluded evidence must not contain "
                "duplicate chunk IDs."
            )

        if self.retrieved_count == 0 and self.context:
            raise ValueError(
                "An empty retrieval result cannot produce a non-empty context."
            )

    @property
    def selected_count(self) -> int:
        """Return the number of evidence items included in the context."""

        return len(self.selected_evidence)

    @property
    def excluded_count(self) -> int:
        """Return the number of evidence items excluded from the context."""

        return len(self.excluded_evidence)

    @property
    def has_exclusions(self) -> bool:
        """Return whether any retrieved evidence was excluded."""

        return bool(self.excluded_evidence)

    @property
    def is_estimated(self) -> bool:
        """Return whether the final token count is an estimate."""

        return not self.is_exact
