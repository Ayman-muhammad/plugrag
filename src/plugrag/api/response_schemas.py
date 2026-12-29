"""
Public HTTP response schemas for the PlugRAG API.

These models define the external response contracts for:
    - POST /v1/rag/query
    - POST /v1/documents

They are deliberately separate from application result models.

Responsibilities:
    - Expose stable, explicitly defined response structures.
    - Preserve execution and generation status distinctions.
    - Represent evidence with source provenance.
    - Report context token accounting without overstating exactness.
    - Support only artifacts that were successfully produced before a failure.
    - Prevent internal prompts and raw exception diagnostics from becoming
      part of the public HTTP contract.
    - Represent document-upload outcomes without exposing internal paths
      or raw exception messages.

The response mapper is responsible for translating application results
into these models and for converting immutable internal metadata into
ordinary JSON-compatible values.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

# ---------------------------------------------------------------------------
# Shared response configuration
# ---------------------------------------------------------------------------


class APIResponseModel(BaseModel):
    """Common configuration for immutable public response models."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )


# ---------------------------------------------------------------------------
# Evidence and provenance
# ---------------------------------------------------------------------------


class EvidenceResponse(APIResponseModel):
    """
    A selected evidence item and its original source provenance.

    Character offsets follow the domain convention:
        - start_char is inclusive.
        - end_char is exclusive.

    Metadata is represented using ordinary JSON-compatible values.
    """

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)

    score: float

    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    retrieval_position: int = Field(ge=0)

    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_character_offsets(self) -> EvidenceResponse:
        """Ensure that the evidence character range is valid."""

        if self.end_char <= self.start_char:
            raise ValueError(
                "end_char must be greater than start_char."
            )

        return self


class ExcludedEvidenceResponse(APIResponseModel):
    """
    An evidence item retrieved but excluded from the final context.

    The API exposes the exclusion decision and provenance identifier,
    rather than duplicating the excluded document content.
    """

    chunk_id: str = Field(min_length=1)
    retrieval_position: int = Field(ge=0)

    reason: Literal["exceeds_budget"]

    token_count: int = Field(ge=0)


# ---------------------------------------------------------------------------
# Context accounting
# ---------------------------------------------------------------------------


class ContextAccountingResponse(APIResponseModel):
    """
    Public accounting information for context assembly.

    is_exact explicitly distinguishes tokenizer measurements from
    estimation strategies. counter_id identifies the implementation
    responsible for the reported measurement.
    """

    token_count: int = Field(ge=0)
    max_tokens: int = Field(ge=0)

    counter_id: str = Field(min_length=1)
    is_exact: bool

    retrieved_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    excluded_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_evidence_counts(self) -> ContextAccountingResponse:
        """Ensure every retrieved item is accounted for exactly once."""

        if self.retrieved_count != (
            self.selected_count + self.excluded_count
        ):
            raise ValueError(
                "retrieved_count must equal selected_count "
                "plus excluded_count."
            )

        if self.token_count > self.max_tokens:
            raise ValueError(
                "token_count cannot exceed max_tokens."
            )

        return self


# ---------------------------------------------------------------------------
# Generation metadata
# ---------------------------------------------------------------------------


class GenerationUsageResponse(APIResponseModel):
    """
    Token usage reported by the generation provider.

    None means that the provider did not report the corresponding value.
    It must not be interpreted as zero.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class GenerationMetadataResponse(APIResponseModel):
    """
    Public generation execution metadata.

    Generated text is exposed separately through the top-level answer
    field. This model can also represent a failed generation operation
    that produced no response.
    """

    status: Literal["completed", "incomplete", "failed"]

    duration_ms: float = Field(ge=0)

    model_name: str | None = Field(default=None, min_length=1)

    completion_status: Literal["completed", "incomplete"] | None = None

    finish_reason: str | None = None

    usage: GenerationUsageResponse | None = None

    @model_validator(mode="after")
    def validate_generation_metadata(self) -> GenerationMetadataResponse:
        """Keep generation status consistent with response metadata."""

        if self.status == "failed":
            if (
                self.completion_status is not None
                or self.model_name is not None
                or self.finish_reason is not None
                or self.usage is not None
            ):
                raise ValueError(
                    "Failed generation metadata cannot contain "
                    "successful response metadata."
                )

        elif self.status == "completed":
            if self.completion_status != "completed":
                raise ValueError(
                    "Completed generation requires completed "
                    "completion_status."
                )

            if self.model_name is None:
                raise ValueError(
                    "Successful generation metadata requires model_name."
                )

        elif self.status == "incomplete":
            if self.completion_status != "incomplete":
                raise ValueError(
                    "Incomplete generation requires incomplete "
                    "completion_status."
                )

            if self.model_name is None:
                raise ValueError(
                    "Successful generation metadata requires model_name."
                )

        return self


# ---------------------------------------------------------------------------
# Sanitized failure information
# ---------------------------------------------------------------------------


class FailureResponse(APIResponseModel):
    """
    Safe public description of an operational RAG failure.

    Internal exception messages and provider-specific diagnostics are
    intentionally excluded. The message is controlled by the API layer,
    not copied from RAGResult.error_message.
    """

    stage: Literal[
        "retrieval",
        "context_assembly",
        "prompt_construction",
        "generation",
    ]

    code: Literal["rag_operation_failed"] = "rag_operation_failed"

    message: str = Field(
        default="The RAG operation could not be completed.",
        min_length=1,
    )


# ---------------------------------------------------------------------------
# Complete RAG query response
# ---------------------------------------------------------------------------


class RAGQueryResponse(APIResponseModel):
    """
    Public response contract for POST /v1/rag/query.

    Optional artifacts represent pipeline stages that may not have
    completed successfully. Their absence must not be interpreted as
    an empty successful result.

    Failure-stage invariants:
        - Retrieval failure exposes no downstream artifacts.
        - Context-assembly failure exposes no assembled context or evidence.
        - Prompt-construction failure preserves completed context assembly.
        - Generation failure preserves completed context assembly and
          exposes failed generation metadata.
        - Failed responses never expose an answer.

    The API deliberately does not expose unclassified retrieval snapshots
    when context assembly fails.
    """

    status: Literal[
        "completed",
        "incomplete",
        "no_evidence",
        "failed",
    ]

    duration_ms: float = Field(ge=0)

    answer: str | None = None

    generation: GenerationMetadataResponse | None = None

    evidence: list[EvidenceResponse] = Field(default_factory=list)

    excluded_evidence: list[ExcludedEvidenceResponse] = Field(
        default_factory=list
    )

    context: ContextAccountingResponse | None = None

    failure: FailureResponse | None = None

    @model_validator(mode="after")
    def validate_execution_contract(self) -> RAGQueryResponse:
        """Enforce consistency between the overall status and its artifacts."""

        self._validate_context_evidence_consistency()

        if self.status == "completed":
            self._validate_generated_status("completed")

        elif self.status == "incomplete":
            self._validate_generated_status("incomplete")

        elif self.status == "no_evidence":
            self._validate_no_evidence_status()

        elif self.status == "failed":
            self._validate_failure_artifacts()

        if self.status != "failed" and self.failure is not None:
            raise ValueError(
                "Non-failed responses cannot contain failure information."
            )

        return self

    def _validate_context_evidence_consistency(self) -> None:
        """Validate evidence counts and original retrieval positions."""

        if self.context is None:
            if self.evidence or self.excluded_evidence:
                raise ValueError(
                    "Evidence records require context accounting."
                )
            return

        if len(self.evidence) != self.context.selected_count:
            raise ValueError(
                "Evidence length must match context.selected_count."
            )

        if len(self.excluded_evidence) != self.context.excluded_count:
            raise ValueError(
                "Excluded evidence length must match "
                "context.excluded_count."
            )

        positions = [
            item.retrieval_position
            for item in self.evidence
        ] + [
            item.retrieval_position
            for item in self.excluded_evidence
        ]

        if len(positions) != len(set(positions)):
            raise ValueError(
                "Evidence retrieval positions must be unique."
            )

        if any(
            position >= self.context.retrieved_count
            for position in positions
        ):
            raise ValueError(
                "Evidence retrieval positions must fall within "
                "the retrieved evidence range."
            )

    def _validate_no_evidence_status(self) -> None:
        """Validate a successfully completed context assembly with no selection."""

        if self.context is None:
            raise ValueError(
                "NO_EVIDENCE requires successful context accounting."
            )

        if self.context.selected_count != 0:
            raise ValueError(
                "NO_EVIDENCE requires zero selected evidence."
            )

        if self.answer is not None or self.generation is not None:
            raise ValueError(
                "NO_EVIDENCE cannot contain generated output."
            )

        if self.failure is not None:
            raise ValueError(
                "NO_EVIDENCE cannot contain failure information."
            )

    def _validate_failure_artifacts(self) -> None:
        """
        Ensure preserved failure artifacts agree with the failed stage.

        Each failure stage has a precise set of valid public artifacts.
        Earlier successful stages may be preserved, but artifacts from
        stages that did not complete must not be presented as successful.
        """

        if self.failure is None:
            raise ValueError(
                "FAILED responses require sanitized failure information."
            )

        if self.answer is not None:
            raise ValueError(
                "FAILED responses cannot expose a successful answer."
            )

        stage = self.failure.stage

        if stage == "retrieval":
            if (
                self.context is not None
                or self.evidence
                or self.excluded_evidence
                or self.generation is not None
            ):
                raise ValueError(
                    "Retrieval failures cannot contain downstream "
                    "context, evidence, or generation artifacts."
                )

        elif stage == "context_assembly":
            if (
                self.context is not None
                or self.evidence
                or self.excluded_evidence
                or self.generation is not None
            ):
                raise ValueError(
                    "Context-assembly failures cannot expose successfully "
                    "assembled context or evidence."
                )

        elif stage == "prompt_construction":
            self._validate_preserved_context_for_failure(
                "Prompt-construction failures"
            )

            if self.generation is not None:
                raise ValueError(
                    "Failures before generation cannot contain generation "
                    "metadata."
                )

        elif stage == "generation":
            self._validate_preserved_context_for_failure(
                "Generation-stage failures"
            )

            if self.generation is None:
                raise ValueError(
                    "Generation-stage failures require failed generation "
                    "metadata."
                )

            if self.generation.status != "failed":
                raise ValueError(
                    "A failed RAG response cannot contain successful "
                    "generation metadata. Generation-stage failures "
                    "require failed generation metadata."
                )

    def _validate_preserved_context_for_failure(self, description: str) -> None:
        """Require completed context assembly before a later-stage failure."""

        if self.context is None:
            raise ValueError(
                f"{description} require completed context accounting."
            )

        if self.context.selected_count == 0:
            raise ValueError(
                f"{description} require selected evidence."
            )

    def _validate_generated_status(
        self,
        expected_status: Literal["completed", "incomplete"],
    ) -> None:
        """Validate completed or incomplete generated outcomes."""

        if self.context is None:
            raise ValueError(
                "Generated responses require context accounting."
            )

        if self.context.selected_count == 0:
            raise ValueError(
                "Generated responses require selected evidence."
            )

        if self.generation is None:
            raise ValueError(
                "Generated responses require generation metadata."
            )

        if self.generation.status != expected_status:
            raise ValueError(
                "RAG and generation statuses must match."
            )

        if self.answer is None or not self.answer.strip():
            raise ValueError(
                "Generated responses require non-empty answer text."
            )


# ---------------------------------------------------------------------------
# Document upload responses
# ---------------------------------------------------------------------------


class DocumentUploadErrorResponse(APIResponseModel):
    """
    Sanitized error information for an individual uploaded file.

    Error codes are stable public classifications. Raw exception messages,
    filesystem paths, and infrastructure diagnostics are never exposed.
    """

    code: Literal[
        "unsupported_file_type",
        "file_too_large",
        "storage_failed",
        "indexing_failed",
    ]

    message: str = Field(min_length=1)


class DocumentUploadFileResponse(APIResponseModel):
    """
    Public indexing outcome for one uploaded document.

    The filename is display metadata only. Stored filesystem names and
    paths are deliberately excluded from this response.
    """

    filename: str = Field(min_length=1)

    status: Literal[
        "indexed",
        "partial_success",
        "skipped",
        "failed",
        "rejected",
    ]

    chunks_created: int = Field(ge=0)
    chunks_embedded: int = Field(ge=0)
    chunks_indexed: int = Field(ge=0)

    duration_ms: float = Field(ge=0)

    error: DocumentUploadErrorResponse | None = None

    @model_validator(mode="after")
    def validate_upload_file_result(self) -> DocumentUploadFileResponse:
        """Enforce consistent counts and error information for each file."""

        if self.chunks_embedded > self.chunks_created:
            raise ValueError(
                "chunks_embedded cannot exceed chunks_created."
            )

        if self.chunks_indexed > self.chunks_embedded:
            raise ValueError(
                "chunks_indexed cannot exceed chunks_embedded."
            )

        if self.status in {"failed", "rejected"}:
            if self.error is None:
                raise ValueError(
                    "Failed and rejected uploads require error information."
                )
        elif self.error is not None:
            raise ValueError(
                "Successful and skipped uploads cannot contain error information."
            )

        if self.status == "rejected" and any(
            (
                self.chunks_created,
                self.chunks_embedded,
                self.chunks_indexed,
            )
        ):
            raise ValueError(
                "Rejected uploads cannot report processed chunks."
            )

        if self.status == "skipped" and self.chunks_indexed != 0:
            raise ValueError(
                "Skipped uploads cannot report indexed chunks."
            )

        if self.status == "indexed" and not (
            self.chunks_created
            == self.chunks_embedded
            == self.chunks_indexed
        ):
            raise ValueError(
                "Indexed uploads require all created chunks "
                "to be embedded and indexed."
            )

        if self.status == "partial_success" and self.chunks_indexed <= 0:
            raise ValueError(
                "Partial-success uploads require indexed chunks."
            )

        return self


class DocumentUploadResponse(APIResponseModel):
    """
    Aggregate response for POST /v1/documents.

    Each file has an independent outcome. Aggregate counts are derived
    from the per-file statuses and must account for every submitted file.
    """

    total_files: int = Field(ge=0)

    indexed_count: int = Field(ge=0)
    partial_success_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)

    files: list[DocumentUploadFileResponse]

    @model_validator(mode="after")
    def validate_upload_aggregate(self) -> DocumentUploadResponse:
        """Ensure aggregate counts match the individual file results."""

        if self.total_files != len(self.files):
            raise ValueError(
                "total_files must match the number of file results."
            )

        expected_counts = {
            "indexed_count": "indexed",
            "partial_success_count": "partial_success",
            "skipped_count": "skipped",
            "failed_count": "failed",
            "rejected_count": "rejected",
        }

        for field_name, file_status in expected_counts.items():
            actual_count = sum(
                result.status == file_status
                for result in self.files
            )

            if getattr(self, field_name) != actual_count:
                raise ValueError(
                    f"{field_name} must match the number of "
                    f"{file_status} file results."
                )

        return self


__all__ = [
    "ContextAccountingResponse",
    "DocumentUploadErrorResponse",
    "DocumentUploadFileResponse",
    "DocumentUploadResponse",
    "EvidenceResponse",
    "ExcludedEvidenceResponse",
    "FailureResponse",
    "GenerationMetadataResponse",
    "GenerationUsageResponse",
    "RAGQueryResponse",
]
