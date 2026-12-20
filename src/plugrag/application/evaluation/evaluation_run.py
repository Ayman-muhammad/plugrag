
"""
Evaluation run model.

An EvaluationRun represents one execution of a retrieval evaluation
dataset. It wraps the evaluation result with execution identity,
timestamp, and configuration metadata.

The model belongs to the application layer because it describes an
application-level evaluation execution rather than a core domain entity.

It deliberately contains no persistence or serialization logic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from plugrag.application.evaluation.evaluation_result import (
    EvaluationDatasetResult,
)


def _validate_unicode_scalar_string(value: str, path: str) -> None:
    """
    Reject strings containing unpaired Unicode surrogate code points.

    Python strings can contain surrogate code points in the range
    U+D800 through U+DFFF. These values are not valid Unicode scalar
    values and cannot be encoded using strict UTF-8.

    Rejecting them at the application-model boundary prevents failures
    later when identifiers or configuration values are serialized or
    encoded by an infrastructure adapter.

    Valid supplementary Unicode characters, such as emoji, are accepted.

    Args:
        value:
            String to validate.
        path:
            Logical location of the string, used in error messages.

    Raises:
        ValueError:
            If the string contains an unpaired surrogate code point.
    """

    for index, character in enumerate(value):
        code_point = ord(character)

        if 0xD800 <= code_point <= 0xDFFF:
            raise ValueError(
                f"{path} contains an invalid Unicode surrogate "
                f"at character index {index}."
            )


def _freeze_json_value(value: Any, path: str = "configuration") -> Any:
    """
    Validate and recursively freeze a JSON-compatible value.

    Supported values:
        - None
        - bool
        - str containing valid Unicode scalar values
        - int
        - finite float
        - mappings with non-empty string keys
        - lists and tuples

    Mappings become read-only mapping proxies. Lists and tuples become
    tuples. This prevents callers from mutating nested configuration
    after an EvaluationRun has been created.

    Mapping keys and string values are checked for invalid Unicode
    surrogate code points. This is important because configuration
    metadata must remain safely serializable by persistence adapters.

    Arbitrary Python objects are rejected because configuration must
    remain portable across persistence adapters.

    Args:
        value:
            Value to validate and recursively freeze.
        path:
            Logical location of the value, used in error messages.

    Returns:
        An immutable representation of the validated value.

    Raises:
        TypeError:
            If a value or mapping key has an unsupported type.
        ValueError:
            If a number is non-finite or a string contains an invalid
            Unicode surrogate code point.
    """

    # JSON null is represented by None. Booleans must be handled before
    # integers because bool is a subclass of int in Python.
    if value is None or isinstance(value, bool):
        return value

    # Strings require explicit Unicode validation before being accepted.
    if isinstance(value, str):
        _validate_unicode_scalar_string(value, path)
        return value

    # Integers are JSON-compatible and have no finiteness constraint.
    if isinstance(value, int):
        return value

    # JSON does not support NaN or infinity as standard numeric values.
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number.")

        return value

    # Recursively validate mappings and freeze them to prevent mutation.
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}

        for key, nested_value in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(
                    f"{path} mapping keys must be non-empty strings."
                )

            # Validate keys as well as values. A surrogate in a key can
            # cause the same UTF-8 serialization failures as one in a value.
            _validate_unicode_scalar_string(
                key,
                path=f"{path} mapping key",
            )

            frozen[key] = _freeze_json_value(
                nested_value,
                path=f"{path}.{key}",
            )

        return MappingProxyType(frozen)

    # Lists and tuples are both accepted as JSON arrays. Convert both
    # into tuples so callers cannot mutate nested configuration.
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json_value(
                item,
                path=f"{path}[{index}]",
            )
            for index, item in enumerate(value)
        )

    # Reject sets, custom objects, dates, bytes, and other values that
    # cannot be represented by the supported JSON-compatible contract.
    raise TypeError(
        f"{path} contains unsupported value type "
        f"{type(value).__name__!r}; configuration must be JSON-compatible."
    )


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """
    One identifiable execution of an evaluation dataset.

    Attributes:
        result:
            Complete evaluation outcome, including successful and failed
            case results and aggregate metrics.
        run_id:
            Unique identifier for this execution. A UUID is generated
            when one is not supplied.
        created_at:
            Time at which the run was created. Naive timestamps are
            rejected to avoid ambiguous timezone interpretation.
        configuration:
            Immutable, JSON-compatible metadata describing the retrieval
            and evaluation configuration used for this run.

    Configuration examples include:

        {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "retrieval_limit": 10,
            "vector_store": "qdrant",
            "chunking_strategy": "recursive",
        }

    The model does not infer configuration from private service state.
    Callers must explicitly provide metadata they want recorded.
    """

    result: EvaluationDatasetResult
    run_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(
        default_factory=lambda: datetime.now(UTC)
    )
    configuration: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Validate and normalize the benchmark run.

        Validation happens at construction time so invalid identifiers,
        timestamps, or configuration metadata cannot enter the application
        through an EvaluationRun instance.
        """

        # The result must be the application evaluation result model.
        if not isinstance(self.result, EvaluationDatasetResult):
            raise TypeError(
                "Evaluation run result must be an EvaluationDatasetResult."
            )

        # Validate the identifier type and reject empty or whitespace-only
        # identifiers before performing any normalization.
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("Evaluation run ID cannot be empty.")

        # Validate Unicode before the identifier can reach a persistence
        # adapter that may encode it as UTF-8.
        _validate_unicode_scalar_string(
            self.run_id,
            path="Evaluation run ID",
        )

        # Validate the original value before stripping whitespace.
        # Otherwise, leading or trailing control characters could be
        # silently removed during normalization.
        if any(ord(character) < 32 for character in self.run_id):
            raise ValueError(
                "Evaluation run ID cannot contain control characters."
            )

        normalized_run_id = self.run_id.strip()

        if not normalized_run_id:
            raise ValueError("Evaluation run ID cannot be empty.")

        # A timestamp must be a datetime with an unambiguous timezone.
        if not isinstance(self.created_at, datetime):
            raise TypeError("Evaluation run timestamp must be a datetime.")

        if (
            self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError(
                "Evaluation run timestamp must include timezone information."
            )

        # Store all timestamps in UTC to provide consistent ordering and
        # comparison regardless of the caller's original timezone.
        normalized_timestamp = self.created_at.astimezone(UTC)

        # Configuration is intentionally caller-supplied. The model does
        # not inspect private retrieval-service or infrastructure state.
        if not isinstance(self.configuration, Mapping):
            raise TypeError("Evaluation run configuration must be a mapping.")

        # Validate and recursively freeze configuration before storing it.
        frozen_configuration = _freeze_json_value(self.configuration)

        # frozen=True prevents ordinary assignment, but object.__setattr__
        # is appropriate inside __post_init__ for validated normalization.
        object.__setattr__(self, "run_id", normalized_run_id)
        object.__setattr__(self, "created_at", normalized_timestamp)
        object.__setattr__(self, "configuration", frozen_configuration)
