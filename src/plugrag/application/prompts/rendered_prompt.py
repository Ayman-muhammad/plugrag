"""
Immutable application-level representation of a rendered prompt.

RenderedPrompt records the resolved prompt text together with the
identity and version of the template from which it originated.

It is deliberately independent of any generation provider.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """
    Immutable output of prompt construction.

    Attributes:
        template_id:
            Stable identity of the source PromptTemplate.
        template_version:
            Exact version of the source PromptTemplate.
        prompt:
            Fully rendered primary prompt text.
        system_instruction:
            Optional fully rendered system instruction.

    This model records rendered content. It does not perform template
    substitution, escaping, token counting, or provider execution.
    """

    template_id: str
    template_version: str
    prompt: str
    system_instruction: str | None = None

    def __post_init__(self) -> None:
        """Validate prompt provenance and rendered text."""

        self._validate_required_string(
            self.template_id,
            "template_id",
        )
        self._validate_required_string(
            self.template_version,
            "template_version",
        )
        self._validate_required_string(
            self.prompt,
            "prompt",
        )

        if self.system_instruction is not None:
            self._validate_required_string(
                self.system_instruction,
                "system_instruction",
            )

    @staticmethod
    def _validate_required_string(value: object, field_name: str) -> None:
        """Reject values that are not non-empty strings."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )
