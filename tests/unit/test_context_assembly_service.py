"""Unit tests for deterministic RAG context assembly."""

from collections.abc import Iterable

import pytest

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_result import (
    EvidenceExclusionReason,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.context.token_counter import TokenCount
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence


def make_evidence(
    chunk_id: str,
    content: str,
    *,
    source: str = "handbook.pdf",
    document_id: str = "document-001",
    chunk_index: int = 0,
    start_char: int = 0,
    end_char: int | None = None,
) -> RetrievedEvidence:
    """Create valid immutable evidence for service tests."""

    return RetrievedEvidence(
        chunk_id=chunk_id,
        document_id=document_id,
        source=source,
        content=content,
        score=0.95,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=len(content) if end_char is None else end_char,
        metadata={},
    )


class CharacterTokenCounter:
    """
    Deterministic test counter using character length as an estimate.

    This is deliberately an estimator, not a real tokenizer. It makes
    budget-boundary behavior easy to test deterministically.
    """

    def __init__(self, *, counter_id: str = "character-estimator-v1") -> None:
        self.counter_id = counter_id
        self.calls: list[str] = []

    def count_tokens(self, text: str) -> TokenCount:
        self.calls.append(text)

        return TokenCount(
            count=len(text),
            counter_id=self.counter_id,
            is_exact=False,
        )


class ExactCharacterTokenCounter:
    """Deterministic exact test counter for verifying exactness propagation."""

    def count_tokens(self, text: str) -> TokenCount:
        return TokenCount(
            count=len(text),
            counter_id="exact-character-test-v1",
            is_exact=True,
        )


class ChangingIdentityTokenCounter:
    """Test counter that deliberately changes identity between calls."""

    def __init__(self) -> None:
        self.calls = 0

    def count_tokens(self, text: str) -> TokenCount:
        self.calls += 1

        return TokenCount(
            count=len(text),
            counter_id=f"counter-version-{self.calls}",
            is_exact=False,
        )


class ChangingExactnessTokenCounter:
    """Test counter that deliberately changes exactness between calls."""

    def __init__(self) -> None:
        self.calls = 0

    def count_tokens(self, text: str) -> TokenCount:
        self.calls += 1

        return TokenCount(
            count=len(text),
            counter_id="stable-counter-v1",
            is_exact=self.calls == 1,
        )


class InvalidResultTokenCounter:
    """Test counter that violates the TokenCounter return contract."""

    def count_tokens(self, text: str) -> str:
        return str(len(text))


class FailingTokenCounter:
    """Test counter that propagates a tokenizer failure."""

    def count_tokens(self, text: str) -> TokenCount:
        raise RuntimeError("Tokenizer unavailable.")


class FinalMeasurementDriftCounter:
    """
    Test counter that makes the final measurement exceed the budget.

    The first candidate measurement fits the budget. The independent
    final measurement deliberately exceeds it.
    """

    def __init__(self) -> None:
        self.calls = 0

    def count_tokens(self, text: str) -> TokenCount:
        self.calls += 1

        count = len(text)

        if self.calls == 2:
            count += 100

        return TokenCount(
            count=count,
            counter_id="drifting-counter-v1",
            is_exact=False,
        )


class FinalMeasurementMismatchCounter:
    """
    Test counter whose final measurement changes but remains in budget.

    This verifies that the service rejects inconsistent accounting even
    when the final count would otherwise satisfy the configured budget.
    """

    def __init__(self) -> None:
        self.calls = 0

    def count_tokens(self, text: str) -> TokenCount:
        self.calls += 1

        count = len(text)

        if self.calls == 2:
            count += 1

        return TokenCount(
            count=count,
            counter_id="mismatching-counter-v1",
            is_exact=False,
        )


class TestContextAssemblyService:
    """Behavioral tests for context assembly."""

    def test_selects_single_evidence_with_provenance(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence(
                "chunk-001",
                "Evidence content.",
                source="handbook.pdf",
                document_id="document-001",
            ),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(max_tokens=500),
        )

        expected_context = (
            "[Source: handbook.pdf | Document: document-001 | "
            "Chunk: chunk-001]\n"
            "Evidence content."
        )

        assert result.context == expected_context
        assert result.selected_count == 1
        assert result.excluded_count == 0
        assert result.selected_evidence[0].evidence is evidence[0]
        assert result.selected_evidence[0].retrieval_position == 0
        assert result.token_count == len(expected_context)
        assert result.counter_id == "character-estimator-v1"
        assert result.is_exact is False
        assert result.is_estimated is True

    def test_omits_provenance_when_policy_disables_it(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "First passage."),
            make_evidence("chunk-002", "Second passage."),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=100,
                separator="\n---\n",
                include_provenance=False,
            ),
        )

        assert result.context == "First passage.\n---\nSecond passage."
        assert "[Source:" not in result.context
        assert result.token_count == len(result.context)

    def test_preserves_original_retrieval_order(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "First."),
            make_evidence("chunk-002", "Second."),
            make_evidence("chunk-003", "Third."),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=500,
                include_provenance=False,
            ),
        )

        assert result.context == "First.\n\nSecond.\n\nThird."
        assert [
            item.evidence.chunk_id for item in result.selected_evidence
        ] == ["chunk-001", "chunk-002", "chunk-003"]

        assert [
            item.retrieval_position for item in result.selected_evidence
        ] == [0, 1, 2]

    def test_includes_evidence_at_exact_budget_boundary(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "exact boundary"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=len("exact boundary"),
                include_provenance=False,
            ),
        )

        assert result.context == "exact boundary"
        assert result.token_count == len("exact boundary")
        assert result.selected_count == 1
        assert result.excluded_count == 0

    def test_excludes_evidence_that_exceeds_budget(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "123456"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=5,
                include_provenance=False,
            ),
        )

        assert result.context == ""
        assert result.selected_count == 0
        assert result.excluded_count == 1

        exclusion = result.excluded_evidence[0]

        assert exclusion.chunk_id == "chunk-001"
        assert exclusion.retrieval_position == 0
        assert exclusion.reason is EvidenceExclusionReason.EXCEEDS_BUDGET
        assert exclusion.token_count == 6

    def test_considers_later_evidence_after_earlier_item_exceeds_budget(
        self,
    ) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "123456"),
            make_evidence("chunk-002", "abc"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=5,
                include_provenance=False,
            ),
        )

        assert result.context == "abc"
        assert result.selected_count == 1
        assert result.excluded_count == 1

        assert result.selected_evidence[0].evidence.chunk_id == "chunk-002"
        assert result.selected_evidence[0].retrieval_position == 1

        assert result.excluded_evidence[0].chunk_id == "chunk-001"
        assert result.excluded_evidence[0].retrieval_position == 0

    def test_counts_separator_as_part_of_candidate_context(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "abc"),
            make_evidence("chunk-002", "de"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=5,
                separator="|",
                include_provenance=False,
            ),
        )

        # "abc" fits. "abc|de" has six characters and does not.
        assert result.context == "abc"
        assert result.token_count == 3
        assert result.selected_count == 1
        assert result.excluded_count == 1
        assert result.excluded_evidence[0].token_count == 6

    def test_counts_complete_candidate_context_not_sum_of_individual_counts(
        self,
    ) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "abc"),
            make_evidence("chunk-002", "de"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=6,
                separator="|",
                include_provenance=False,
            ),
        )

        assert result.context == "abc|de"
        assert result.token_count == 6

        # First candidate, second complete candidate, final verification.
        assert counter.calls == [
            "abc",
            "abc|de",
            "abc|de",
        ]

    def test_records_original_positions_when_evidence_is_excluded(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "1234567"),
            make_evidence("chunk-002", "abc"),
            make_evidence("chunk-003", "1234567"),
            make_evidence("chunk-004", "de"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=6,
                separator="|",
                include_provenance=False,
            ),
        )

        assert result.context == "abc|de"

        assert [
            item.retrieval_position for item in result.selected_evidence
        ] == [1, 3]

        assert [
            item.retrieval_position for item in result.excluded_evidence
        ] == [0, 2]

        assert result.retrieved_count == 4

    def test_empty_retrieval_returns_empty_context(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        result = service.assemble(
            (),
            ContextAssemblyPolicy(max_tokens=100),
        )

        assert result.context == ""
        assert result.token_count == 0
        assert result.selected_count == 0
        assert result.excluded_count == 0
        assert result.retrieved_count == 0
        assert result.counter_id == "character-estimator-v1"
        assert result.is_exact is False

        assert counter.calls == [""]

    def test_accepts_generator_input(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        def evidence_generator() -> Iterable[RetrievedEvidence]:
            yield make_evidence("chunk-001", "First.")
            yield make_evidence("chunk-002", "Second.")

        result = service.assemble(
            evidence_generator(),
            ContextAssemblyPolicy(
                max_tokens=100,
                include_provenance=False,
            ),
        )

        assert result.context == "First.\n\nSecond."
        assert result.retrieved_count == 2

    def test_rejects_duplicate_chunk_ids_before_tokenization(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "First."),
            make_evidence("chunk-001", "Duplicate."),
        )

        with pytest.raises(ValueError, match="duplicate chunk IDs"):
            service.assemble(
                evidence,
                ContextAssemblyPolicy(max_tokens=100),
            )

        assert counter.calls == []

    def test_rejects_invalid_evidence_item(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        with pytest.raises(TypeError, match="RetrievedEvidence"):
            service.assemble(
                ("invalid",),  # type: ignore[arg-type]
                ContextAssemblyPolicy(max_tokens=100),
            )

        assert counter.calls == []

    def test_rejects_string_as_evidence_collection(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        with pytest.raises(TypeError, match="iterable of RetrievedEvidence"):
            service.assemble(
                "not evidence",  # type: ignore[arg-type]
                ContextAssemblyPolicy(max_tokens=100),
            )

    def test_rejects_invalid_policy(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        with pytest.raises(TypeError, match="ContextAssemblyPolicy"):
            service.assemble(
                (),
                None,  # type: ignore[arg-type]
            )

        assert counter.calls == []

    def test_rejects_counter_without_count_tokens(self) -> None:
        with pytest.raises(TypeError, match="count_tokens"):
            ContextAssemblyService(object())  # type: ignore[arg-type]

    def test_rejects_invalid_token_counter_return_value(self) -> None:
        service = ContextAssemblyService(
            InvalidResultTokenCounter()  # type: ignore[arg-type]
        )

        with pytest.raises(TypeError, match="TokenCount"):
            service.assemble(
                (make_evidence("chunk-001", "Evidence."),),
                ContextAssemblyPolicy(max_tokens=100),
            )

    def test_propagates_token_counter_failures(self) -> None:
        service = ContextAssemblyService(
            FailingTokenCounter()  # type: ignore[arg-type]
        )

        with pytest.raises(RuntimeError, match="Tokenizer unavailable"):
            service.assemble(
                (make_evidence("chunk-001", "Evidence."),),
                ContextAssemblyPolicy(max_tokens=100),
            )

    def test_rejects_counter_identity_change(self) -> None:
        service = ContextAssemblyService(
            ChangingIdentityTokenCounter()  # type: ignore[arg-type]
        )

        evidence = (
            make_evidence("chunk-001", "First."),
            make_evidence("chunk-002", "Second."),
        )

        with pytest.raises(RuntimeError, match="identity changed"):
            service.assemble(
                evidence,
                ContextAssemblyPolicy(max_tokens=100),
            )

    def test_rejects_counter_exactness_change(self) -> None:
        service = ContextAssemblyService(
            ChangingExactnessTokenCounter()  # type: ignore[arg-type]
        )

        evidence = (
            make_evidence("chunk-001", "First."),
            make_evidence("chunk-002", "Second."),
        )

        with pytest.raises(RuntimeError, match="exactness changed"):
            service.assemble(
                evidence,
                ContextAssemblyPolicy(max_tokens=100),
            )

    def test_rejects_final_measurement_that_exceeds_budget(self) -> None:
        service = ContextAssemblyService(
            FinalMeasurementDriftCounter()  # type: ignore[arg-type]
        )

        evidence = (
            make_evidence("chunk-001", "Evidence."),
        )

        with pytest.raises(RuntimeError, match="final context exceeds"):
            service.assemble(
                evidence,
                ContextAssemblyPolicy(
                    max_tokens=100,
                    include_provenance=False,
                ),
            )

    def test_rejects_final_measurement_mismatch_within_budget(self) -> None:
        service = ContextAssemblyService(
            FinalMeasurementMismatchCounter()  # type: ignore[arg-type]
        )

        with pytest.raises(
            RuntimeError,
            match="does not match the measurement",
        ):
            service.assemble(
                (make_evidence("chunk-001", "Evidence."),),
                ContextAssemblyPolicy(
                    max_tokens=100,
                    include_provenance=False,
                ),
            )

    def test_preserves_unicode_evidence_without_normalization(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        content = "Kiswahili: habari 🌍 | العربية | café | e\u0301"
        evidence = (make_evidence("chunk-001", content),)

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=len(content),
                include_provenance=False,
            ),
        )

        assert result.context == content
        assert result.token_count == len(content)
        assert counter.calls == [content, content]

    def test_preserves_overlapping_chunks_from_the_same_document(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence(
                "chunk-001",
                "abcdefghij",
                document_id="document-001",
                chunk_index=0,
                start_char=0,
                end_char=10,
            ),
            make_evidence(
                "chunk-002",
                "fghijklmno",
                document_id="document-001",
                chunk_index=1,
                start_char=5,
                end_char=15,
            ),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=100,
                separator="|",
                include_provenance=False,
            ),
        )

        assert result.context == "abcdefghij|fghijklmno"
        assert result.selected_count == 2
        assert [
            item.evidence.chunk_id for item in result.selected_evidence
        ] == ["chunk-001", "chunk-002"]

    def test_preserves_estimated_counts_for_selected_and_excluded_evidence(
        self,
    ) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "abc"),
            make_evidence("chunk-002", "long"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=3,
                include_provenance=False,
            ),
        )

        assert result.context == "abc"
        assert result.token_count == 3
        assert result.is_exact is False
        assert result.is_estimated is True
        assert result.counter_id == "character-estimator-v1"

        exclusion = result.excluded_evidence[0]
        assert exclusion.chunk_id == "chunk-002"
        assert exclusion.token_count == len("abc\n\nlong")
        assert exclusion.reason is EvidenceExclusionReason.EXCEEDS_BUDGET

    def test_returns_empty_context_when_all_evidence_exceeds_budget(
        self,
    ) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "oversized"),
            make_evidence("chunk-002", "also-too-large"),
        )

        result = service.assemble(
            evidence,
            ContextAssemblyPolicy(
                max_tokens=2,
                include_provenance=False,
            ),
        )

        assert result.context == ""
        assert result.token_count == 0
        assert result.selected_count == 0
        assert result.excluded_count == 2
        assert result.retrieved_count == 2

        assert [
            item.chunk_id for item in result.excluded_evidence
        ] == ["chunk-001", "chunk-002"]

        assert [
            item.retrieval_position for item in result.excluded_evidence
        ] == [0, 1]

        # Each candidate is measured, followed by the final empty context.
        assert counter.calls == [
            "oversized",
            "also-too-large",
            "",
        ]

    def test_repeated_assembly_is_deterministic(self) -> None:
        counter = CharacterTokenCounter()
        service = ContextAssemblyService(counter)

        evidence = (
            make_evidence("chunk-001", "First."),
            make_evidence("chunk-002", "1234567"),
            make_evidence("chunk-003", "Third."),
        )
        policy = ContextAssemblyPolicy(
            max_tokens=13,
            separator="|",
            include_provenance=False,
        )

        first_result = service.assemble(evidence, policy)
        second_result = service.assemble(evidence, policy)

        assert second_result == first_result
        assert second_result.context == "First.|Third."

        assert [
            item.evidence.chunk_id
            for item in second_result.selected_evidence
        ] == ["chunk-001", "chunk-003"]

        assert [
            item.chunk_id for item in second_result.excluded_evidence
        ] == ["chunk-002"]

    def test_propagates_exact_token_count_classification(self) -> None:
        service = ContextAssemblyService(ExactCharacterTokenCounter())

        result = service.assemble(
            (make_evidence("chunk-001", "Evidence."),),
            ContextAssemblyPolicy(
                max_tokens=100,
                include_provenance=False,
            ),
        )

        assert result.counter_id == "exact-character-test-v1"
        assert result.is_exact is True
        assert result.is_estimated is False
