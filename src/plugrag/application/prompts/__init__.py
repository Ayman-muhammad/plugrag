"""
Public application-level prompt management contracts.

This package exposes immutable prompt definitions and their rendered
representations. Prompt construction and execution are implemented
by separate application services.
"""

from plugrag.application.prompts.prompt_template import PromptTemplate
from plugrag.application.prompts.rendered_prompt import RenderedPrompt

__all__ = [
    "PromptTemplate",
    "RenderedPrompt",
]
