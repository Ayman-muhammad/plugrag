"""Unit tests for immutable context assembly policy and result models."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_result import (
    ContextAssemblyResult,
    EvidenceExclusionReason,
    ExcludedEvidence,
    SelectedEvidence,
)
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence


def make_evidence(
    chunk_id: str,
    *,
    content: str = "Evidence content.",
) -> RetrievedEvidence:
    """Create a valid immutable evidence snapshot for testing."""

    return RetrievedEvidence(
        chunk_id=chunk_id,
        document_id="document-001",
        source="handbook.pdf",
        content=content,
        score=0.95,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata={},
    )


def make_selected(
    chunk_id: str,
    *,
    retrieval_position: int = 0,
    content: str = "Evidence content.",
) -> SelectedEvidence:
    """Create a selected evidence record with its original position."""

    return SelectedEvidence(
        evidence=make_evidence(chunk_id, content=content),
        retrieval_position=retrieval_position,
    )


def make_exclusion(
    chunk_id: str,
    *,
    retrieval_position: int = 1,
    token_count: int = 150,
) -> ExcludedEvidence:
    """Create a valid evidence exclusion record for testing."""

    return ExcludedEvidence(
        chunk_id=chunk_id,
        retrieval_position=retrieval_position,
        reason=EvidenceExclusionReason.EXCEEDS_BUDGET,
        token_count=token_count,
    )


def make_result(
    *,
    context: str = "Rendered evidence.",
    selected_evidence: tuple[SelectedEvidence, ...] | None = None,
    excluded_evidence: tuple[ExcludedEvidence, ...] = (),
    token_count: int = 10,
    max_tokens: int = 100,
    retrieved_count: int | None = None,
) -> ContextAssemblyResult:
    """Create a valid context assembly result for testing."""

    selected = (
        (make_selected("chunk-001", retrieval_position=0),)
        if selected_evidence is None
        else selected_evidence
    )

    total_retrieved = (
        len(selected) + len(excluded_evidence)
        if retrieved_count is None
        else retrieved_count
    )

    return ContextAssemblyResult(
        context=context,
        selected_evidence=selected,
        excluded_evidence=excluded_evidence,
        token_count=token_count,
        max_tokens=max_tokens,
        counter_id="test-tokenizer-v1",
        is_exact=True,
        retrieved_count=total_retrieved,
    )


class TestContextAssemblyPolicy:
    """Validation tests for context assembly configuration."""

    def test_accepts_valid_policy(self) -> None:
        policy = ContextAssemblyPolicy(max_tokens=100)

        assert policy.max_tokens == 100
        assert policy.separator == "\n\n"
        assert policy.include_provenance is True

    def test_accepts_custom_policy(self) -> None:
        policy = ContextAssemblyPolicy(
            max_tokens=500,
            separator="\n---\n",
            include_provenance=False,
        )

        assert policy.max_tokens == 500
        assert policy.separator == "\n---\n"
        assert policy.include_provenance is False

    @pytest.mark.parametrize(
        "invalid_budget",
        [True, False, 1.5, "100", None],
    )
    def test_rejects_non_integer_budget(
        self,
        invalid_budget: object,
    ) -> None:
        with pytest.raises(TypeError, match="integer"):
            ContextAssemblyPolicy(
                max_tokens=invalid_budget,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("invalid_budget", [0, -1])
    def test_rejects_non_positive_budget(self, invalid_budget: int) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            ContextAssemblyPolicy(max_tokens=invalid_budget)

    @pytest.mark.parametrize(
        "invalid_separator",
        ["", None, 10],
    )
    def test_rejects_invalid_separator(
        self,
        invalid_separator: object,
    ) -> None:
        with pytest.raises(ValueError, match="separator"):
            ContextAssemblyPolicy(
                max_tokens=100,
                separator=invalid_separator,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "invalid_provenance",
        [1, 0, "true", None],
    )
    def test_rejects_non_boolean_provenance_setting(
        self,
        invalid_provenance: object,
    ) -> None:
        with pytest.raises(TypeError, match="boolean"):
            ContextAssemblyPolicy(
                max_tokens=100,
                include_provenance=invalid_provenance,  # type: ignore[arg-type]
            )

    def test_policy_is_immutable(self) -> None:
        policy = ContextAssemblyPolicy(max_tokens=100)

        with pytest.raises(FrozenInstanceError):
            policy.max_tokens = 200  # type: ignore[misc]


class TestSelectedEvidence:
    """Validation tests for selected evidence records."""

    def test_accepts_valid_selected_evidence(self) -> None:
        selected = make_selected(
            "chunk-001",
            retrieval_position=2,
        )

        assert selected.evidence.chunk_id == "chunk-001"
        assert selected.retrieval_position == 2

    def test_rejects_non_evidence_value(self) -> None:
        with pytest.raises(TypeError, match="RetrievedEvidence"):
            SelectedEvidence(
                evidence="invalid",  # type: ignore[arg-type]
                retrieval_position=0,
            )

    @pytest.mark.parametrize(
        "invalid_position",
        [True, False, 1.5, "1", None],
    )
    def test_rejects_non_integer_retrieval_position(
        self,
        invalid_position: object,
    ) -> None:
        with pytest.raises(TypeError, match="integer"):
            SelectedEvidence(
                evidence=make_evidence("chunk-001"),
                retrieval_position=invalid_position,  # type: ignore[arg-type]
            )

    def test_rejects_negative_retrieval_position(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            make_selected(
                "chunk-001",
                retrieval_position=-1,
            )

    def test_selected_evidence_is_immutable(self) -> None:
        selected = make_selected("chunk-001")

        with pytest.raises(FrozenInstanceError):
            selected.retrieval_position = 2  # type: ignore[misc]


class TestExcludedEvidence:
    """Validation tests for explicit evidence exclusion records."""

    def test_accepts_valid_exclusion(self) -> None:
        exclusion = make_exclusion("chunk-002")

        assert exclusion.chunk_id == "chunk-002"
        assert exclusion.retrieval_position == 1
        assert exclusion.reason is EvidenceExclusionReason.EXCEEDS_BUDGET
        assert exclusion.token_count == 150

    @pytest.mark.parametrize("invalid_id", ["", " ", None, 42])
    def test_rejects_invalid_chunk_id(self, invalid_id: object) -> None:
        with pytest.raises(ValueError, match="chunk_id"):
            ExcludedEvidence(
                chunk_id=invalid_id,  # type: ignore[arg-type]
                retrieval_position=0,
                reason=EvidenceExclusionReason.EXCEEDS_BUDGET,
                token_count=100,
            )

    @pytest.mark.parametrize(
        "invalid_position",
        [True, False, 1.5, "1", None],
    )
    def test_rejects_non_integer_retrieval_position(
        self,
        invalid_position: object,
    ) -> None:
        with pytest.raises(TypeError, match="integer"):
            ExcludedEvidence(
                chunk_id="chunk-001",
                retrieval_position=invalid_position,  # type: ignore[arg-type]
                reason=EvidenceExclusionReason.EXCEEDS_BUDGET,
                token_count=100,
            )

    def test_rejects_negative_retrieval_position(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            make_exclusion(
                "chunk-001",
                retrieval_position=-1,
            )

    def test_rejects_invalid_reason(self) -> None:
        with pytest.raises(TypeError, match="EvidenceExclusionReason"):
            ExcludedEvidence(
                chunk_id="chunk-001",
                retrieval_position=0,
                reason="exceeds_budget",  # type: ignore[arg-type]
                token_count=100,
            )

    def test_rejects_invalid_token_count_type(self) -> None:
        with pytest.raises(TypeError, match="integer"):
            ExcludedEvidence(
                chunk_id="chunk-001",
                retrieval_position=0,
                reason=EvidenceExclusionReason.EXCEEDS_BUDGET,
                token_count=True,  # type: ignore[arg-type]
            )

    def test_rejects_negative_token_count(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            make_exclusion("chunk-001", token_count=-1)

    def test_rejects_zero_count_for_budget_exclusion(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            make_exclusion("chunk-001", token_count=0)

    def test_exclusion_is_immutable(self) -> None:
        exclusion = make_exclusion("chunk-001")

        with pytest.raises(FrozenInstanceError):
            exclusion.token_count = 200  # type: ignore[misc]


class TestContextAssemblyResult:
    """Validation and invariant tests for complete assembly results."""

    def test_accepts_valid_result(self) -> None:
        result = make_result()

        assert result.context == "Rendered evidence."
        assert result.token_count == 10
        assert result.max_tokens == 100
        assert result.counter_id == "test-tokenizer-v1"
        assert result.is_exact is True
        assert result.retrieved_count == 1

    def test_accepts_estimated_token_count(self) -> None:
        result = ContextAssemblyResult(
            context="Estimated context.",
            selected_evidence=(make_selected("chunk-001"),),
            excluded_evidence=(),
            token_count=15,
            max_tokens=100,
            counter_id="character-estimator-v1",
            is_exact=False,
            retrieved_count=1,
        )

        assert result.is_exact is False
        assert result.is_estimated is True

    def test_accepts_empty_retrieval_result(self) -> None:
        result = make_result(
            context="",
            selected_evidence=(),
            excluded_evidence=(),
            token_count=0,
            retrieved_count=0,
        )

        assert result.selected_count == 0
        assert result.excluded_count == 0
        assert result.has_exclusions is False

    def test_accepts_selected_and_excluded_evidence(self) -> None:
        result = make_result(
            selected_evidence=(
                make_selected("chunk-001", retrieval_position=0),
                make_selected("chunk-003", retrieval_position=2),
            ),
            excluded_evidence=(
                make_exclusion(
                    "chunk-002",
                    retrieval_position=1,
                    token_count=150,
                ),
            ),
            retrieved_count=3,
        )

        assert result.selected_count == 2
        assert result.excluded_count == 1
        assert result.has_exclusions is True

    def test_rejects_non_string_context(self) -> None:
        with pytest.raises(TypeError, match="context"):
            make_result(
                context=None,  # type: ignore[arg-type]
            )

    def test_rejects_non_tuple_selected_evidence(self) -> None:
        with pytest.raises(TypeError, match="selected_evidence"):
            make_result(
                selected_evidence=[make_selected("chunk-001")],  # type: ignore[arg-type]
            )

    def test_rejects_invalid_selected_evidence_item(self) -> None:
        with pytest.raises(TypeError, match="SelectedEvidence"):
            make_result(
                selected_evidence=("invalid",),  # type: ignore[arg-type]
            )

    def test_rejects_non_tuple_exclusions(self) -> None:
        with pytest.raises(TypeError, match="excluded_evidence"):
            make_result(
                excluded_evidence=[make_exclusion("chunk-002")],  # type: ignore[arg-type]
            )

    def test_rejects_invalid_exclusion_item(self) -> None:
        with pytest.raises(TypeError, match="ExcludedEvidence"):
            make_result(
                excluded_evidence=("invalid",),  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "invalid_count",
        [True, False, 1.5, "10", None],
    )
    def test_rejects_invalid_final_token_count_type(
        self,
        invalid_count: object,
    ) -> None:
        with pytest.raises(TypeError, match="integer"):
            make_result(
                token_count=invalid_count,  # type: ignore[arg-type]
            )

    def test_rejects_negative_final_token_count(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            make_result(token_count=-1)

    @pytest.mark.parametrize(
        "invalid_budget",
        [True, False, 1.5, "100", None],
    )
    def test_rejects_invalid_budget_type(
        self,
        invalid_budget: object,
    ) -> None:
        with pytest.raises(TypeError, match="integer"):
            make_result(
                max_tokens=invalid_budget,  # type: ignore[arg-type]
            )

    def test_rejects_non_positive_budget(self) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            make_result(max_tokens=0)

    def test_rejects_final_context_exceeding_budget(self) -> None:
        with pytest.raises(ValueError, match="cannot exceed"):
            make_result(
                token_count=101,
                max_tokens=100,
            )

    def test_rejects_empty_counter_identity(self) -> None:
        with pytest.raises(ValueError, match="counter_id"):
            ContextAssemblyResult(
                context="context",
                selected_evidence=(make_selected("chunk-001"),),
                excluded_evidence=(),
                token_count=10,
                max_tokens=100,
                counter_id=" ",
                is_exact=True,
                retrieved_count=1,
            )

    def test_rejects_non_boolean_exactness(self) -> None:
        with pytest.raises(TypeError, match="boolean"):
            ContextAssemblyResult(
                context="context",
                selected_evidence=(make_selected("chunk-001"),),
                excluded_evidence=(),
                token_count=10,
                max_tokens=100,
                counter_id="test-tokenizer-v1",
                is_exact=1,  # type: ignore[arg-type]
                retrieved_count=1,
            )

    def test_rejects_negative_retrieved_count(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            make_result(retrieved_count=-1)

    def test_rejects_unclassified_retrieved_evidence(self) -> None:
        with pytest.raises(
            ValueError,
            match="account for every original retrieval position",
        ):
            make_result(
                selected_evidence=(make_selected("chunk-001"),),
                excluded_evidence=(),
                retrieved_count=2,
            )

    def test_rejects_duplicate_chunk_ids_across_collections(self) -> None:
        with pytest.raises(ValueError, match="duplicate chunk IDs"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-001", retrieval_position=0),
                ),
                excluded_evidence=(
                    make_exclusion(
                        "chunk-001",
                        retrieval_position=1,
                    ),
                ),
                retrieved_count=2,
            )

    def test_rejects_duplicate_selected_chunk_ids(self) -> None:
        with pytest.raises(ValueError, match="duplicate chunk IDs"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-001", retrieval_position=0),
                    make_selected("chunk-001", retrieval_position=1),
                ),
                retrieved_count=2,
            )

    def test_rejects_exclusion_position_outside_retrieval_range(self) -> None:
        with pytest.raises(ValueError, match="original retrieval sequence"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-001", retrieval_position=0),
                ),
                excluded_evidence=(
                    make_exclusion(
                        "chunk-002",
                        retrieval_position=2,
                    ),
                ),
                retrieved_count=2,
            )

    def test_rejects_duplicate_exclusion_positions(self) -> None:
        with pytest.raises(ValueError, match="duplicate retrieval positions"):
            make_result(
                selected_evidence=(),
                excluded_evidence=(
                    make_exclusion(
                        "chunk-002",
                        retrieval_position=0,
                    ),
                    make_exclusion(
                        "chunk-003",
                        retrieval_position=0,
                    ),
                ),
                retrieved_count=2,
            )

    def test_rejects_duplicate_positions_across_collections(self) -> None:
        with pytest.raises(ValueError, match="duplicate retrieval positions"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-001", retrieval_position=0),
                ),
                excluded_evidence=(
                    make_exclusion(
                        "chunk-002",
                        retrieval_position=0,
                    ),
                ),
                retrieved_count=1,
            )

    def test_rejects_selected_evidence_out_of_retrieval_order(self) -> None:
        with pytest.raises(ValueError, match="Selected evidence"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-002", retrieval_position=1),
                    make_selected("chunk-001", retrieval_position=0),
                ),
                retrieved_count=2,
            )

    def test_rejects_exclusions_out_of_retrieval_order(self) -> None:
        with pytest.raises(ValueError, match="Excluded evidence"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-002", retrieval_position=1),
                ),
                excluded_evidence=(
                    make_exclusion(
                        "chunk-003",
                        retrieval_position=2,
                    ),
                    make_exclusion(
                        "chunk-001",
                        retrieval_position=0,
                    ),
                ),
                retrieved_count=3,
            )

    def test_rejects_missing_retrieval_position(self) -> None:
        with pytest.raises(ValueError, match="every original retrieval position"):
            make_result(
                selected_evidence=(
                    make_selected("chunk-001", retrieval_position=0),
                    make_selected("chunk-003", retrieval_position=2),
                ),
                excluded_evidence=(),
                retrieved_count=3,
            )

    def test_rejects_non_empty_context_for_empty_retrieval(self) -> None:
        with pytest.raises(ValueError, match="empty retrieval"):
            make_result(
                context="Unexpected context.",
                selected_evidence=(),
                excluded_evidence=(),
                retrieved_count=0,
            )

    def test_result_is_immutable(self) -> None:
        result = make_result()

        with pytest.raises(FrozenInstanceError):
            result.context = "Changed context."  # type: ignore[misc]

    def test_selected_evidence_remains_a_tuple(self) -> None:
        selected = make_selected("chunk-001")
        result = make_result(selected_evidence=(selected,))

        assert isinstance(result.selected_evidence, tuple)
        assert result.selected_evidence[0] is selected

    def test_result_properties_report_consistent_counts(self) -> None:
        result = make_result(
            selected_evidence=(
                make_selected("chunk-001", retrieval_position=0),
                make_selected("chunk-003", retrieval_position=2),
            ),
            excluded_evidence=(
                make_exclusion(
                    "chunk-002",
                    retrieval_position=1,
                ),
            ),
            retrieved_count=3,
        )

        assert result.selected_count == 2
        assert result.excluded_count == 1
        assert result.has_exclusions is True
        assert result.is_estimated is False
