"""
Immutable policy governing RAG evidence-context assembly.

The policy defines the maximum token budget for the rendered evidence
context and the formatting conventions used when combining evidence.

This is an application-level policy. It deliberately does not define
the model's total context window, generation output budget, or any
provider-specific configuration.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ContextAssemblyPolicy:
    """
    Configuration for deterministic evidence-context assembly.

    Attributes:
        max_tokens:
            Maximum number of tokens permitted in the complete rendered
            evidence context. This must be a positive integer.

        separator:
            Exact string inserted between rendered evidence entries.
            Separators are part of the token budget.

        include_provenance:
            Whether rendered entries include source and chunk identifiers.
            Enabled by default to preserve source traceability.

    The policy does not truncate evidence or alter evidence content.
    """

    max_tokens: int
    separator: str = "\n\n"
    include_provenance: bool = True

    def __post_init__(self) -> None:
        """Validate policy values without silently changing configuration."""

        if isinstance(self.max_tokens, bool) or not isinstance(
            self.max_tokens, int
        ):
            raise TypeError("max_tokens must be an integer.")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        if not isinstance(self.separator, str) or not self.separator:
            raise ValueError("separator must be a non-empty string.")

        if not isinstance(self.include_provenance, bool):
            raise TypeError("include_provenance must be a boolean.")
