
"""Immutable snapshots of evidence returned by retrieval.

A retrieval result contains an EmbeddedChunk, which in turn references a
mutable Chunk. Passing that object directly into later RAG stages would
allow changes to the original chunk or its metadata to alter the evidence
after retrieval.

RetrievedEvidence creates an independent snapshot at the application
boundary. It preserves the provenance and relevance score needed by
context assembly and source attribution without retaining mutable domain
objects.

Metadata follows the JSON data model:
    - null
    - strings
    - booleans
    - integers
    - finite floating-point numbers
    - mappings with string keys
    - lists and tuples

Mappings are recursively copied into read-only mapping proxies. Lists and
tuples are recursively copied into tuples. Unsupported values, cyclic
containers, and non-finite floats are rejected.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import TypeAlias

from plugrag.domain.models.vector_search_result import VectorSearchResult

FrozenJSONScalar: TypeAlias = None | bool | int | float | str
FrozenJSONValue: TypeAlias = (
    FrozenJSONScalar
    | tuple["FrozenJSONValue", ...]
    | Mapping[str, "FrozenJSONValue"]
)


def _freeze_json_value(
    value: object,
    *,
    path: str,
    active_container_ids: set[int],
) -> FrozenJSONValue:
    """Validate, copy, and recursively freeze a JSON-compatible value.

    ``active_container_ids`` detects cycles while still allowing the same
    non-cyclic object to appear in separate branches of the metadata tree.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Metadata value at {path} must be a finite number."
            )
        return value

    if isinstance(value, Mapping):
        container_id = id(value)
        if container_id in active_container_ids:
            raise ValueError(
                f"Metadata at {path} contains a cyclic mapping."
            )

        active_container_ids.add(container_id)
        try:
            frozen_mapping: dict[str, FrozenJSONValue] = {}

            for key, nested_value in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"Metadata mapping key at {path} must be a string; "
                        f"received {type(key).__name__}."
                    )

                frozen_mapping[key] = _freeze_json_value(
                    nested_value,
                    path=f"{path}.{key}",
                    active_container_ids=active_container_ids,
                )

            return MappingProxyType(frozen_mapping)
        finally:
            active_container_ids.remove(container_id)

    if isinstance(value, (list, tuple)):
        container_id = id(value)
        if container_id in active_container_ids:
            raise ValueError(
                f"Metadata at {path} contains a cyclic sequence."
            )

        active_container_ids.add(container_id)
        try:
            return tuple(
                _freeze_json_value(
                    nested_value,
                    path=f"{path}[{index}]",
                    active_container_ids=active_container_ids,
                )
                for index, nested_value in enumerate(value)
            )
        finally:
            active_container_ids.remove(container_id)

    raise TypeError(
        f"Metadata value at {path} has unsupported type "
        f"{type(value).__name__}; expected JSON-compatible data."
    )


def _validate_non_empty_string(value: object, *, field_name: str) -> str:
    """Validate a required textual provenance field without rewriting it."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")

    return value


def _validate_non_negative_integer(
    value: object,
    *,
    field_name: str,
) -> int:
    """Validate a non-negative integer while explicitly rejecting booleans."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")

    return value


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    """Immutable retrieval evidence with independent source provenance.

    The model intentionally stores primitive provenance fields rather than
    retaining a Chunk or EmbeddedChunk reference.

    Character offsets use the same convention as CharacterChunker:
    ``start_char`` is inclusive and ``end_char`` is exclusive.
    """

    chunk_id: str
    document_id: str
    source: str
    content: str
    score: float
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Mapping[str, FrozenJSONValue]

    def __post_init__(self) -> None:
        """Validate fields and defensively freeze metadata."""

        _validate_non_empty_string(
            self.chunk_id,
            field_name="chunk_id",
        )
        _validate_non_empty_string(
            self.document_id,
            field_name="document_id",
        )
        _validate_non_empty_string(
            self.source,
            field_name="source",
        )
        _validate_non_empty_string(
            self.content,
            field_name="content",
        )

        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, Real)
            or not math.isfinite(self.score)
        ):
            raise ValueError("score must be a finite numeric value.")

        _validate_non_negative_integer(
            self.chunk_index,
            field_name="chunk_index",
        )
        _validate_non_negative_integer(
            self.start_char,
            field_name="start_char",
        )
        _validate_non_negative_integer(
            self.end_char,
            field_name="end_char",
        )

        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char.")

        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping.")

        frozen_metadata = _freeze_json_value(
            self.metadata,
            path="metadata",
            active_container_ids=set(),
        )

        # The top-level metadata value is guaranteed to be a mapping because
        # the input was checked above.
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "metadata", frozen_metadata)

    @classmethod
    def from_search_result(
        cls,
        result: VectorSearchResult,
    ) -> RetrievedEvidence:
        """Create an independent evidence snapshot from a search result.

        The snapshot copies all fields required for provenance and later
        citation display. It does not retain the mutable Chunk object or
        the EmbeddedChunk wrapper.
        """

        if not isinstance(result, VectorSearchResult):
            raise TypeError(
                "result must be a VectorSearchResult instance."
            )

        embedded_chunk = result.embedded_chunk
        chunk = embedded_chunk.chunk

        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source=chunk.source,
            content=chunk.content,
            score=result.score,
            chunk_index=chunk.chunk_index,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            metadata=chunk.metadata,
        )
