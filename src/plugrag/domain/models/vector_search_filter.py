"""
Domain model for filtering vector similarity searches.

The filter is independent of any vector database.

Supported conditions:
    - Exact source matching.
    - Exact document ID matching.
    - Exact top-level metadata matching.

All supplied conditions are combined using AND semantics.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType

MetadataValue = str | int | float | bool


@dataclass(frozen=True, slots=True)
class VectorSearchFilter:
    """
    Optional constraints applied during vector similarity search.

    Attributes:
        source:
            Only retrieve chunks belonging to this source.
        document_id:
            Only retrieve chunks belonging to this document.
        metadata:
            Exact top-level metadata key/value matches.

    Example:
        VectorSearchFilter(
            source="finance.pdf",
            metadata={"category": "finance", "verified": True},
        )

    When multiple conditions are supplied, all must match.
    """

    source: str | None = None
    document_id: str | None = None
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and defensively copy filter conditions."""

        for field_name in ("source", "document_id"):
            value = getattr(self, field_name)

            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"{field_name} must be a string or None.")

                if not value.strip():
                    raise ValueError(f"{field_name} cannot be empty.")

                object.__setattr__(self, field_name, value.strip())

        if not isinstance(self.metadata, Mapping):
            raise TypeError("Metadata filters must be supplied as a mapping.")

        validated_metadata: dict[str, MetadataValue] = {}

        for key, value in self.metadata.items():
            if not isinstance(key, str):
                raise TypeError("Metadata filter keys must be strings.")

            if not key.strip():
                raise ValueError("Metadata filter keys cannot be empty.")

            if "." in key:
                raise ValueError(
                    "Metadata filter keys must be top-level keys "
                    "and cannot contain periods."
                )

            if isinstance(value, bool):
                validated_metadata[key] = value
                continue

            if isinstance(value, str):
                validated_metadata[key] = value
                continue

            if isinstance(value, int):
                validated_metadata[key] = value
                continue

            if isinstance(value, float):
                if not isfinite(value):
                    raise ValueError(
                        f"Metadata filter value for {key!r} must be finite."
                    )

                validated_metadata[key] = value
                continue

            raise TypeError(
                f"Metadata filter value for {key!r} must be "
                "a string, integer, float, or boolean."
            )

        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(validated_metadata),
        )

    @property
    def is_empty(self) -> bool:
        """Return whether this filter contains any conditions."""

        return (
            self.source is None
            and self.document_id is None
            and not self.metadata
        )