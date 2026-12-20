"""
Deterministic RAG evidence-context assembly service.

This application service converts immutable retrieval evidence into a
bounded context string suitable for a downstream generation stage.

Responsibilities:
    - Preserve original retrieval order.
    - Render evidence with optional source provenance.
    - Enforce a complete rendered-context token budget.
    - Record every excluded evidence item explicitly.
    - Preserve exact-versus-estimated token-count information.
    - Reject ambiguous or inconsistent token-counting behavior.

The service does not:
    - Retrieve documents.
    - Modify or truncate evidence.
    - Generate prompts or answers.
    - Depend on a concrete tokenizer or LLM provider.
    - Interpret the model's total context-window configuration.

Token counts are measured against the complete rendered candidate context.
Individual evidence token counts are deliberately not added together,
because tokenization is not necessarily additive across text boundaries.
"""

from collections.abc import Iterable

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_result import (
    ContextAssemblyResult,
    EvidenceExclusionReason,
    ExcludedEvidence,
    SelectedEvidence,
)
from plugrag.application.context.token_counter import TokenCount, TokenCounter
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence


class ContextAssemblyService:
    """
    Assemble immutable retrieval evidence within a configured token budget.

    The service is independent of concrete tokenizers. It accepts the
    application-level TokenCounter protocol and validates every returned
    measurement before using it.

    A single assembly operation must use one consistent counter identity
    and exactness classification. The final independent measurement must
    also match the measurement that accepted the final selected context.
    """

    def __init__(self, token_counter: TokenCounter) -> None:
        """
        Initialize the service with an application-compatible token counter.

        Args:
            token_counter:
                Implementation responsible for counting or estimating
                tokens in complete rendered text.

        Raises:
            TypeError:
                If the supplied counter does not expose a callable
                count_tokens method.
        """

        count_method = getattr(token_counter, "count_tokens", None)

        if not callable(count_method):
            raise TypeError(
                "token_counter must expose a callable count_tokens method."
            )

        self._token_counter = token_counter

    def assemble(
        self,
        evidence: Iterable[RetrievedEvidence],
        policy: ContextAssemblyPolicy,
    ) -> ContextAssemblyResult:
        """
        Assemble retrieval evidence without exceeding the configured budget.

        Evidence is considered in original retrieval order. If adding an
        evidence item would exceed the budget, it is excluded and the
        service continues considering later items. This allows a smaller
        later item to fit even when an earlier item does not.

        Every candidate is rendered and counted as a complete context.
        The final selected context is counted independently before the
        result is returned. That final measurement must agree with the
        measurement that originally accepted the final selected context.

        Args:
            evidence:
                Ordered iterable of immutable retrieval evidence.
                Each item must be a RetrievedEvidence instance.

            policy:
                Immutable context assembly policy.

        Returns:
            A ContextAssemblyResult containing the final context, selected
            evidence, exclusions, token accounting and counter identity.

        Raises:
            TypeError:
                If the input collection, an evidence item, or the policy
                has an invalid type, or if the token counter returns an
                invalid result.

            ValueError:
                If duplicate chunk IDs are supplied.

            RuntimeError:
                If the token counter changes identity or exactness during
                the operation, if its final measurement contradicts an
                earlier budget decision, or if the final context exceeds
                the configured budget.

            Exception:
                Exceptions raised by the token counter are propagated.
        """

        if isinstance(evidence, (str, bytes)):
            raise TypeError(
                "evidence must be an iterable of RetrievedEvidence values."
            )

        if not isinstance(policy, ContextAssemblyPolicy):
            raise TypeError("policy must be a ContextAssemblyPolicy instance.")

        # Materialize the iterable once. This ensures that generators and
        # other one-shot iterables can be validated before assembly begins.
        retrieved_evidence = tuple(evidence)

        for position, item in enumerate(retrieved_evidence):
            if not isinstance(item, RetrievedEvidence):
                raise TypeError(
                    "Every evidence item must be a RetrievedEvidence "
                    f"instance; position {position} contains "
                    f"{type(item).__name__}."
                )

        self._validate_unique_chunk_ids(retrieved_evidence)

        selected: list[SelectedEvidence] = []
        excluded: list[ExcludedEvidence] = []
        selected_renderings: list[str] = []

        # The first measurement establishes the counter identity and
        # exactness classification for this assembly operation.
        counter_identity: str | None = None
        counter_exactness: bool | None = None

        # Retain the measurement that accepted the most recently selected
        # candidate. This is the expected count of the final selected
        # context, even if later candidates are excluded.
        selected_context_token_count: int | None = None

        for retrieval_position, item in enumerate(retrieved_evidence):
            candidate_rendering = self._render_evidence(item, policy)

            # Build the full candidate context from previously selected
            # entries and the current candidate. Excluded entries never
            # appear in the rendered context.
            candidate_context = self._join_renderings(
                (*selected_renderings, candidate_rendering),
                separator=policy.separator,
            )

            candidate_count = self._count_tokens(
                candidate_context,
                expected_counter_id=counter_identity,
                expected_exactness=counter_exactness,
            )

            if counter_identity is None:
                counter_identity = candidate_count.counter_id
                counter_exactness = candidate_count.is_exact

            if candidate_count.count <= policy.max_tokens:
                selected.append(
                    SelectedEvidence(
                        evidence=item,
                        retrieval_position=retrieval_position,
                    )
                )
                selected_renderings.append(candidate_rendering)

                # This count now represents the complete selected context.
                # A later exclusion does not change that context.
                selected_context_token_count = candidate_count.count
            else:
                excluded.append(
                    ExcludedEvidence(
                        chunk_id=item.chunk_id,
                        retrieval_position=retrieval_position,
                        reason=EvidenceExclusionReason.EXCEEDS_BUDGET,
                        token_count=candidate_count.count,
                    )
                )

        # An empty retrieval, or a retrieval where every candidate was
        # excluded, still requires an explicit measurement of the empty
        # context. This provides a real counter identity and accounting.
        final_context = self._join_renderings(
            selected_renderings,
            separator=policy.separator,
        )

        final_count = self._count_tokens(
            final_context,
            expected_counter_id=counter_identity,
            expected_exactness=counter_exactness,
        )

        if counter_identity is None:
            counter_identity = final_count.counter_id
            counter_exactness = final_count.is_exact

        if final_count.count > policy.max_tokens:
            raise RuntimeError(
                "The final context exceeds the configured token budget "
                "according to its independent token measurement."
            )

        # If evidence was selected, the final context must be exactly the
        # same text that was measured when its last selected candidate was
        # accepted. A different count indicates nondeterministic or
        # otherwise inconsistent token-counter behavior.
        #
        # When no evidence was selected, there is no earlier accepted
        # candidate measurement to compare against.
        if (
            selected_context_token_count is not None
            and final_count.count != selected_context_token_count
        ):
            raise RuntimeError(
                "The final token measurement does not match the measurement "
                "used to accept the final selected context."
            )

        return ContextAssemblyResult(
            context=final_context,
            selected_evidence=tuple(selected),
            excluded_evidence=tuple(excluded),
            token_count=final_count.count,
            max_tokens=policy.max_tokens,
            counter_id=counter_identity,
            is_exact=counter_exactness,
            retrieved_count=len(retrieved_evidence),
        )

    @staticmethod
    def _validate_unique_chunk_ids(
        evidence: tuple[RetrievedEvidence, ...],
    ) -> None:
        """
        Reject duplicate chunk identifiers before any tokenization.

        Duplicate IDs would make selection and exclusion accounting
        ambiguous and could undermine later source attribution.
        """

        seen_chunk_ids: set[str] = set()

        for item in evidence:
            if item.chunk_id in seen_chunk_ids:
                raise ValueError(
                    "Retrieved evidence must not contain duplicate "
                    f"chunk IDs: {item.chunk_id!r}."
                )

            seen_chunk_ids.add(item.chunk_id)

    @staticmethod
    def _render_evidence(
        evidence: RetrievedEvidence,
        policy: ContextAssemblyPolicy,
    ) -> str:
        """
        Render one evidence item without changing its original content.

        Provenance is rendered in a deterministic format. The content
        follows on a separate line and is preserved verbatim.
        """

        if not policy.include_provenance:
            return evidence.content

        provenance = (
            f"[Source: {evidence.source} | "
            f"Document: {evidence.document_id} | "
            f"Chunk: {evidence.chunk_id}]"
        )

        return f"{provenance}\n{evidence.content}"

    @staticmethod
    def _join_renderings(
        renderings: Iterable[str],
        *,
        separator: str,
    ) -> str:
        """
        Join rendered evidence entries using the exact configured separator.

        The separator is part of the final context and therefore part of
        every candidate token measurement.
        """

        return separator.join(renderings)

    def _count_tokens(
        self,
        text: str,
        *,
        expected_counter_id: str | None,
        expected_exactness: bool | None,
    ) -> TokenCount:
        """
        Count text and enforce the token-counter result contract.

        The counter receives the exact rendered text without trimming,
        normalization or content modification.
        """

        result = self._token_counter.count_tokens(text)

        if not isinstance(result, TokenCount):
            raise TypeError(
                "TokenCounter.count_tokens must return a TokenCount instance."
            )

        if (
            expected_counter_id is not None
            and result.counter_id != expected_counter_id
        ):
            raise RuntimeError(
                "Token counter identity changed during context assembly: "
                f"expected {expected_counter_id!r}, "
                f"received {result.counter_id!r}."
            )

        if (
            expected_exactness is not None
            and result.is_exact != expected_exactness
        ):
            raise RuntimeError(
                "Token counter exactness changed during context assembly."
            )

        return result
