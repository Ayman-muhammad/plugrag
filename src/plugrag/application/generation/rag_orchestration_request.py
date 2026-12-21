"""
Immutable input contract for one RAG orchestration execution.

The request contains query-specific retrieval and generation settings.
Long-lived application dependencies, context policies, and prompt
templates belong to RAGOrchestrationService instead.

Additional prompt variables are copied into a read-only mapping.
The orchestrator owns the reserved ``query`` and ``context`` variables
because their values must come from the actual execution.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType

from plugrag.domain.models.vector_search_filter import VectorSearchFilter

_PROMPT_VARIABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_PROMPT_VARIABLES = frozenset({"query", "context"})


@dataclass(frozen=True, slots=True)
class RAGOrchestrationRequest:
    """
    Validated input for a single end-to-end RAG execution.

    Attributes:
        query:
            Natural-language question used for semantic retrieval and
            supplied to the rendered prompt.

        retrieval_limit:
            Maximum number of vector-search results requested.

        search_filter:
            Optional provider-independent vector-search constraints.

        min_score:
            Optional minimum similarity score applied during retrieval.
            The accepted numeric range is delegated to the vector-store
            implementation because score semantics can vary by metric.

        prompt_variables:
            Additional string variables required by the configured
            prompt template. ``query`` and ``context`` are reserved.

        temperature:
            Optional generation sampling temperature.

        max_output_tokens:
            Optional upper bound on generated output tokens.

        timeout_seconds:
            Optional generation-operation timeout.

    The request does not contain provider-specific model identifiers,
    connection settings, or transport configuration.
    """

    query: str
    retrieval_limit: int = 5
    search_filter: VectorSearchFilter | None = None
    min_score: float | None = None
    prompt_variables: Mapping[str, str] = field(default_factory=dict)

    temperature: float | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        """Validate request fields and defensively freeze prompt variables."""

        self._validate_query()
        self._validate_retrieval_limit()
        self._validate_search_filter()
        self._validate_min_score()
        self._validate_prompt_variables()
        self._validate_generation_options()

    def _validate_query(self) -> None:
        """Require a non-empty natural-language query."""

        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be a non-empty string.")

    def _validate_retrieval_limit(self) -> None:
        """Require a positive integer retrieval limit."""

        if (
            isinstance(self.retrieval_limit, bool)
            or not isinstance(self.retrieval_limit, int)
        ):
            raise TypeError("retrieval_limit must be an integer.")

        if self.retrieval_limit <= 0:
            raise ValueError("retrieval_limit must be greater than zero.")

    def _validate_search_filter(self) -> None:
        """Require the provider-independent filter contract."""

        if self.search_filter is not None and not isinstance(
            self.search_filter,
            VectorSearchFilter,
        ):
            raise TypeError(
                "search_filter must be a VectorSearchFilter instance or None."
            )

    def _validate_min_score(self) -> None:
        """Require an optional finite numeric similarity threshold."""

        if self.min_score is None:
            return

        if isinstance(self.min_score, bool) or not isinstance(
            self.min_score,
            Real,
        ):
            raise TypeError("min_score must be a real number or None.")

        if not math.isfinite(self.min_score):
            raise ValueError("min_score must be finite.")

        object.__setattr__(self, "min_score", float(self.min_score))

    def _validate_prompt_variables(self) -> None:
        """Validate, copy, and freeze additional prompt variables."""

        if not isinstance(self.prompt_variables, Mapping):
            raise TypeError("prompt_variables must be a mapping.")

        validated_variables: dict[str, str] = {}

        for name, value in self.prompt_variables.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Prompt variable names must be non-empty strings."
                )

            if not _PROMPT_VARIABLE_NAME.fullmatch(name):
                raise ValueError(
                    f"Invalid prompt variable name {name!r}; names must "
                    "contain only letters, digits, and underscores, and "
                    "must not begin with a digit."
                )

            if name in _RESERVED_PROMPT_VARIABLES:
                raise ValueError(
                    f"Prompt variable {name!r} is reserved and is supplied "
                    "by the RAG orchestration service."
                )

            if not isinstance(value, str):
                raise TypeError(
                    f"Prompt variable {name!r} must have a string value."
                )

            validated_variables[name] = value

        object.__setattr__(
            self,
            "prompt_variables",
            MappingProxyType(validated_variables),
        )

    def _validate_generation_options(self) -> None:
        """Validate provider-independent generation settings."""

        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(
                self.temperature,
                Real,
            ):
                raise TypeError("temperature must be a real number or None.")

            if not math.isfinite(self.temperature):
                raise ValueError("temperature must be finite.")

            if not 0.0 <= self.temperature <= 2.0:
                raise ValueError(
                    "temperature must be between 0.0 and 2.0."
                )

            object.__setattr__(
                self,
                "temperature",
                float(self.temperature),
            )

        if self.max_output_tokens is not None:
            if (
                isinstance(self.max_output_tokens, bool)
                or not isinstance(self.max_output_tokens, int)
            ):
                raise TypeError(
                    "max_output_tokens must be an integer or None."
                )

            if self.max_output_tokens <= 0:
                raise ValueError(
                    "max_output_tokens must be greater than zero."
                )

        if self.timeout_seconds is not None:
            if isinstance(self.timeout_seconds, bool) or not isinstance(
                self.timeout_seconds,
                Real,
            ):
                raise TypeError(
                    "timeout_seconds must be a real number or None."
                )

            if not math.isfinite(self.timeout_seconds):
                raise ValueError("timeout_seconds must be finite.")

            if self.timeout_seconds <= 0:
                raise ValueError(
                    "timeout_seconds must be greater than zero."
                )

            object.__setattr__(
                self,
                "timeout_seconds",
                float(self.timeout_seconds),
            )