"""
Application service for deterministic prompt construction.

The service resolves explicitly named placeholders in a versioned
PromptTemplate and produces an immutable RenderedPrompt.

Only simple identifier placeholders are supported. Attribute access,
indexing, conversions, and format specifications are deliberately
rejected to keep the template language small and predictable.

Supplied values are treated strictly as strings. They are inserted as
data and are never recursively interpreted as template expressions.

This service does not provide a complete prompt-injection defence.
Template authors remain responsible for establishing trust boundaries
between system instructions and untrusted user or retrieval content.
"""

from __future__ import annotations

from collections.abc import Mapping
from string import Formatter

from plugrag.application.prompts.prompt_template import PromptTemplate
from plugrag.application.prompts.rendered_prompt import RenderedPrompt


class PromptConstructionService:
    """
    Construct immutable rendered prompts from versioned templates.

    The service is stateless and deterministic. It has no dependency
    on generation providers, retrieval infrastructure, or tokenizers.

    A variable must be supplied for every placeholder appearing in
    either the user prompt template or the optional system instruction.
    Variables that are not referenced by the template are rejected.
    """

    def __init__(self) -> None:
        """Initialize the reusable template parser."""

        self._formatter = Formatter()

    def render(
        self,
        template: PromptTemplate,
        variables: Mapping[str, str],
    ) -> RenderedPrompt:
        """
        Resolve a template using an exact set of string variables.

        Args:
            template:
                Versioned prompt definition to render.
            variables:
                Mapping of placeholder names to their literal string
                values. The mapping must contain exactly the variables
                referenced by the template.

        Returns:
            An immutable RenderedPrompt retaining template provenance.

        Raises:
            TypeError:
                If the template, mapping, or variable values have
                unsupported types.
            ValueError:
                If placeholder syntax is malformed or unsupported,
                or if required and supplied variables do not match.

        The caller's mapping and template are never modified.
        """

        if not isinstance(template, PromptTemplate):
            raise TypeError("template must be a PromptTemplate instance.")

        if not isinstance(variables, Mapping):
            raise TypeError("variables must be a mapping.")

        # Snapshot the supplied mapping so rendering uses a consistent
        # set of values and never mutates caller-owned data.
        supplied_variables = dict(variables)

        self._validate_variables(supplied_variables)

        # Both prompt sections share one explicit variable namespace.
        # A placeholder appearing in both sections needs only one value.
        required_variables = self._collect_required_variables(template)

        supplied_names = set(supplied_variables)

        missing_variables = required_variables - supplied_names
        unexpected_variables = supplied_names - required_variables

        if missing_variables or unexpected_variables:
            diagnostics: list[str] = []

            if missing_variables:
                diagnostics.append(
                    "missing variables: "
                    + ", ".join(sorted(missing_variables))
                )

            if unexpected_variables:
                diagnostics.append(
                    "unexpected variables: "
                    + ", ".join(sorted(unexpected_variables))
                )

            raise ValueError(
                "Prompt variables do not match template placeholders ("
                + "; ".join(diagnostics)
                + ")."
            )

        rendered_prompt = self._render_text(
            template.user_prompt_template,
            supplied_variables,
        )

        rendered_system_instruction = (
            self._render_text(
                template.system_instruction,
                supplied_variables,
            )
            if template.system_instruction is not None
            else None
        )

        return RenderedPrompt(
            template_id=template.template_id,
            template_version=template.version,
            prompt=rendered_prompt,
            system_instruction=rendered_system_instruction,
        )

    def _collect_required_variables(
        self,
        template: PromptTemplate,
    ) -> set[str]:
        """Collect unique placeholders from all template sections."""

        required = self._extract_placeholders(
            template.user_prompt_template
        )

        if template.system_instruction is not None:
            required.update(
                self._extract_placeholders(
                    template.system_instruction
                )
            )

        return required

    def _extract_placeholders(self, text: str) -> set[str]:
        """
        Parse and validate placeholder expressions.

        Python's Formatter parser is used only for syntactic parsing.
        The accepted language is intentionally narrower than Python's
        full formatting syntax.
        """

        placeholders: set[str] = set()

        try:
            parsed_parts = self._formatter.parse(text)

            for _, field_name, format_spec, conversion in parsed_parts:
                # Literal text and escaped braces have no field name.
                if field_name is None:
                    continue

                if not field_name.isidentifier():
                    raise ValueError(
                        "Prompt placeholders must use simple identifiers."
                    )

                if conversion is not None:
                    raise ValueError(
                        "Prompt placeholder conversions are not supported."
                    )

                if format_spec:
                    raise ValueError(
                        "Prompt placeholder format specifications "
                        "are not supported."
                    )

                placeholders.add(field_name)

        except ValueError as exc:
            raise ValueError(
                f"Invalid prompt template syntax: {exc}"
            ) from exc

        return placeholders

    @staticmethod
    def _validate_variables(
        variables: dict[object, object],
    ) -> None:
        """Validate placeholder names and literal string values."""

        for name, value in variables.items():
            if not isinstance(name, str):
                raise TypeError(
                    "Prompt variable names must be strings."
                )

            if not name.isidentifier():
                raise ValueError(
                    "Prompt variable names must be valid identifiers."
                )

            if not isinstance(value, str):
                raise TypeError(
                    f"Value for prompt variable '{name}' "
                    "must be a string."
                )

    def _render_text(
        self,
        text: str,
        variables: Mapping[str, str],
    ) -> str:
        """Perform substitution after strict syntax validation."""

        # Placeholder syntax was validated before this operation.
        # Since all field names are simple identifiers and all values
        # are strings, no attribute/index traversal or executable
        # template expressions can be introduced by supplied values.
        return text.format_map(variables)
