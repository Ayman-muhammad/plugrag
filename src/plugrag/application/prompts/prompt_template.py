"""
Immutable, versioned application-level prompt template.

A PromptTemplate defines reusable instructions and prompt structure.
It deliberately contains no provider-specific settings or rendering
logic. Rendering and placeholder resolution belong to a separate
application service.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """
    Reusable, versioned definition of an application prompt.

    Attributes:
        template_id:
            Stable identifier for the logical prompt, such as
            "grounded_qa".
        version:
            Explicit version identifier used to track prompt changes.
            This is intentionally not restricted to semantic versioning.
        user_prompt_template:
            Template text that will eventually be rendered into the
            primary prompt supplied to a generation provider.
        system_instruction:
            Optional system-level instruction governing model behaviour.

    Placeholder validation and rendering are intentionally delegated
    to the prompt construction service.
    """

    template_id: str
    version: str
    user_prompt_template: str
    system_instruction: str | None = None

    def __post_init__(self) -> None:
        """Validate template identity and textual content."""

        self._validate_required_string(
            self.template_id,
            "template_id",
        )
        self._validate_required_string(
            self.version,
            "version",
        )
        self._validate_required_string(
            self.user_prompt_template,
            "user_prompt_template",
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
