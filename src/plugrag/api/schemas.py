"""
HTTP request schemas for the PlugRAG API.

These Pydantic models define the external HTTP contract. They are
deliberately separate from domain and application models.

The API layer translates validated requests into
RAGOrchestrationRequest and VectorSearchFilter instances.

Retrieval limit policy:
    - None means the client omitted retrieval_limit.
    - The configured deployment default is resolved by the API boundary.
    - An explicitly supplied positive integer overrides that default.

Minimum score policy:
    - Accept finite integer and floating-point values.
    - Reject booleans and implicit numeric coercion.
    - Do not impose a universal score range because score semantics
      depend on the configured vector similarity metric.
    - Delegate final normalization to the application contract.
"""

from __future__ import annotations

import math
import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

# Keep prompt variable names consistent with the application contract.
_PROMPT_VARIABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_PROMPT_VARIABLES = frozenset({"query", "context"})

# VectorSearchFilter supports scalar metadata values and top-level keys only.
MetadataScalar = StrictStr | StrictInt | StrictFloat | StrictBool


class RAGQueryFilters(BaseModel):
    """Optional document and metadata filters for retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    source: StrictStr | None = None
    document_id: StrictStr | None = None
    metadata: dict[StrictStr, MetadataScalar] = Field(default_factory=dict)

    @field_validator("source", "document_id")
    @classmethod
    def validate_optional_identifiers(
        cls,
        value: str | None,
    ) -> str | None:
        """Reject blank identifiers without silently rewriting input."""

        if value is not None and not value.strip():
            raise ValueError("Filter identifiers cannot be blank.")

        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata_keys(
        cls,
        value: dict[str, MetadataScalar],
    ) -> dict[str, MetadataScalar]:
        """Require non-empty, top-level metadata keys."""

        for key in value:
            if not key.strip():
                raise ValueError("Metadata keys cannot be blank.")

            if "." in key:
                raise ValueError(
                    "Metadata filter keys must be top-level keys "
                    "and cannot contain periods."
                )

        return value


class RAGQueryRequest(BaseModel):
    """
    Public request contract for POST /v1/rag/query.

    Provider selection, model names, database paths, and infrastructure
    configuration are intentionally excluded. Those are deployment
    concerns and must never be controlled by an arbitrary HTTP client.

    retrieval_limit is optional at the HTTP boundary because its default
    belongs to deployment configuration rather than this public schema.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    query: StrictStr = Field(
        min_length=1,
        description="Question to answer using retrieved evidence.",
    )

    retrieval_limit: StrictInt | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum evidence items to retrieve. If omitted, the "
            "deployment-configured retrieval default is used."
        ),
    )

    filters: RAGQueryFilters | None = Field(
        default=None,
        description="Optional source, document, and metadata filters.",
    )

    min_score: StrictInt | StrictFloat | None = Field(
        default=None,
        description="Optional finite minimum retrieval similarity score.",
    )

    prompt_variables: dict[StrictStr, StrictStr] = Field(
        default_factory=dict,
        description="Additional variables required by the configured prompt.",
    )

    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional generation sampling temperature.",
    )

    max_output_tokens: StrictInt | None = Field(
        default=None,
        gt=0,
        description="Optional maximum generated output token count.",
    )

    timeout_seconds: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional generation operation timeout in seconds.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject whitespace-only questions without altering the question."""

        if not value.strip():
            raise ValueError("query cannot contain only whitespace.")

        return value

    @field_validator("min_score", "temperature", "timeout_seconds")
    @classmethod
    def validate_finite_numeric_values(
        cls,
        value: float | None,
    ) -> float | None:
        """Reject NaN and infinity before values reach application services."""

        if value is not None and not math.isfinite(value):
            raise ValueError("Numeric request values must be finite.")

        return value

    @field_validator("prompt_variables")
    @classmethod
    def validate_prompt_variables(
        cls,
        value: dict[str, str],
    ) -> dict[str, str]:
        """Validate prompt variable names and protect reserved variables."""

        for name in value:
            if not name.strip():
                raise ValueError("Prompt variable names cannot be blank.")

            if not _PROMPT_VARIABLE_NAME.fullmatch(name):
                raise ValueError(
                    f"Invalid prompt variable name {name!r}; names must "
                    "contain only letters, digits, and underscores, and "
                    "must not begin with a digit."
                )

            if name in _RESERVED_PROMPT_VARIABLES:
                raise ValueError(
                    f"Prompt variable '{name}' is reserved by PlugRAG."
                )

        return value

    @model_validator(mode="after")
    def validate_request_contract(self) -> RAGQueryRequest:
        """Enforce cross-field HTTP request invariants."""

        if self.filters is not None and (
            self.filters.source is None
            and self.filters.document_id is None
            and not self.filters.metadata
        ):
            raise ValueError(
                "filters must contain at least one filtering condition."
            )

        return self


__all__ = [
    "RAGQueryFilters",
    "RAGQueryRequest",
]
