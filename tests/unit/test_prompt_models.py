"""Tests for immutable application-level prompt models."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.application.prompts import PromptTemplate, RenderedPrompt


class TestPromptTemplate:
    """Validate reusable prompt-template contracts."""

    def test_accepts_valid_template(self) -> None:
        template = PromptTemplate(
            template_id="grounded_qa",
            version="1.0.0",
            system_instruction="Answer using supplied evidence.",
            user_prompt_template="Question: {query}\nEvidence: {context}",
        )

        assert template.template_id == "grounded_qa"
        assert template.version == "1.0.0"
        assert (
            template.system_instruction
            == "Answer using supplied evidence."
        )
        assert (
            template.user_prompt_template
            == "Question: {query}\nEvidence: {context}"
        )

    def test_accepts_template_without_system_instruction(self) -> None:
        template = PromptTemplate(
            template_id="simple_prompt",
            version="1",
            user_prompt_template="Explain {topic}.",
        )

        assert template.system_instruction is None

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("template_id", ""),
            ("template_id", " "),
            ("version", ""),
            ("version", " "),
            ("user_prompt_template", ""),
            ("user_prompt_template", " "),
        ],
    )
    def test_rejects_empty_required_fields(
        self,
        field_name: str,
        value: str,
    ) -> None:
        values = {
            "template_id": "grounded_qa",
            "version": "1.0.0",
            "user_prompt_template": "Question: {query}",
        }
        values[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            PromptTemplate(**values)

    @pytest.mark.parametrize(
        "system_instruction",
        ["", " ", "\t"],
    )
    def test_rejects_empty_system_instruction(
        self,
        system_instruction: str,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="system_instruction",
        ):
            PromptTemplate(
                template_id="grounded_qa",
                version="1.0.0",
                user_prompt_template="Question: {query}",
                system_instruction=system_instruction,
            )

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("template_id", None),
            ("version", 1),
            ("user_prompt_template", 123),
        ],
    )
    def test_rejects_invalid_required_field_types(
        self,
        field_name: str,
        value: object,
    ) -> None:
        values: dict[str, object] = {
            "template_id": "grounded_qa",
            "version": "1.0.0",
            "user_prompt_template": "Question: {query}",
        }
        values[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            PromptTemplate(**values)  # type: ignore[arg-type]

    def test_rejects_invalid_system_instruction_type(self) -> None:
        with pytest.raises(ValueError, match="system_instruction"):
            PromptTemplate(
                template_id="grounded_qa",
                version="1.0.0",
                user_prompt_template="Question: {query}",
                system_instruction=123,  # type: ignore[arg-type]
            )

    def test_preserves_original_text_without_normalization(self) -> None:
        template = PromptTemplate(
            template_id=" grounded_qa ",
            version=" 1.0.0 ",
            user_prompt_template="  Question: {query}\n",
            system_instruction="  Answer carefully. ",
        )

        assert template.template_id == " grounded_qa "
        assert template.version == " 1.0.0 "
        assert template.user_prompt_template == "  Question: {query}\n"
        assert template.system_instruction == "  Answer carefully. "

    def test_template_is_immutable(self) -> None:
        template = PromptTemplate(
            template_id="grounded_qa",
            version="1.0.0",
            user_prompt_template="Question: {query}",
        )

        with pytest.raises(FrozenInstanceError):
            template.version = "2.0.0"  # type: ignore[misc]


class TestRenderedPrompt:
    """Validate rendered prompt contracts and provenance."""

    def test_accepts_valid_rendered_prompt(self) -> None:
        rendered = RenderedPrompt(
            template_id="grounded_qa",
            template_version="1.0.0",
            system_instruction="Use evidence to answer.",
            prompt="Question: What is RAG?\nEvidence: RAG combines retrieval and generation.",
        )

        assert rendered.template_id == "grounded_qa"
        assert rendered.template_version == "1.0.0"
        assert rendered.system_instruction == "Use evidence to answer."
        assert "What is RAG?" in rendered.prompt

    def test_accepts_rendered_prompt_without_system_instruction(self) -> None:
        rendered = RenderedPrompt(
            template_id="simple_prompt",
            template_version="1",
            prompt="Explain distributed systems.",
        )

        assert rendered.system_instruction is None

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("template_id", ""),
            ("template_id", " "),
            ("template_version", ""),
            ("template_version", " "),
            ("prompt", ""),
            ("prompt", " "),
        ],
    )
    def test_rejects_empty_required_fields(
        self,
        field_name: str,
        value: str,
    ) -> None:
        values = {
            "template_id": "grounded_qa",
            "template_version": "1.0.0",
            "prompt": "Question: What is RAG?",
        }
        values[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            RenderedPrompt(**values)

    @pytest.mark.parametrize(
        "system_instruction",
        ["", " ", "\t"],
    )
    def test_rejects_empty_system_instruction(
        self,
        system_instruction: str,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="system_instruction",
        ):
            RenderedPrompt(
                template_id="grounded_qa",
                template_version="1.0.0",
                prompt="Question: What is RAG?",
                system_instruction=system_instruction,
            )

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("template_id", None),
            ("template_version", 1),
            ("prompt", 123),
        ],
    )
    def test_rejects_invalid_required_field_types(
        self,
        field_name: str,
        value: object,
    ) -> None:
        values: dict[str, object] = {
            "template_id": "grounded_qa",
            "template_version": "1.0.0",
            "prompt": "Question: What is RAG?",
        }
        values[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            RenderedPrompt(**values)  # type: ignore[arg-type]

    def test_rejects_invalid_system_instruction_type(self) -> None:
        with pytest.raises(ValueError, match="system_instruction"):
            RenderedPrompt(
                template_id="grounded_qa",
                template_version="1.0.0",
                prompt="Question: What is RAG?",
                system_instruction=123,  # type: ignore[arg-type]
            )

    def test_preserves_original_rendered_text(self) -> None:
        rendered = RenderedPrompt(
            template_id=" grounded_qa ",
            template_version=" 1.0.0 ",
            prompt="  Question: What is RAG?\n",
            system_instruction="  Use evidence. ",
        )

        assert rendered.template_id == " grounded_qa "
        assert rendered.template_version == " 1.0.0 "
        assert rendered.prompt == "  Question: What is RAG?\n"
        assert rendered.system_instruction == "  Use evidence. "

    def test_rendered_prompt_is_immutable(self) -> None:
        rendered = RenderedPrompt(
            template_id="grounded_qa",
            template_version="1.0.0",
            prompt="Question: What is RAG?",
        )

        with pytest.raises(FrozenInstanceError):
            rendered.prompt = "Modified prompt"  # type: ignore[misc]


class TestPromptPackageExports:
    """Ensure public package exports remain available."""

    def test_models_are_available_from_package(self) -> None:
        from plugrag.application.prompts import (
            PromptTemplate as ExportedPromptTemplate,
        )
        from plugrag.application.prompts import (
            RenderedPrompt as ExportedRenderedPrompt,
        )

        assert ExportedPromptTemplate is PromptTemplate
        assert ExportedRenderedPrompt is RenderedPrompt
