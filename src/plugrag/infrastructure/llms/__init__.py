"""
Ollama language-model infrastructure adapters.

This package exposes the public configuration, provider implementation,
and provider-specific exceptions used to integrate Ollama with PlugRAG.

The domain and application layers should depend on the provider-independent
GenerationProvider contract rather than importing Ollama-specific classes.
"""

from plugrag.infrastructure.llms.ollama_config import OllamaConfig
from plugrag.infrastructure.llms.ollama_errors import (
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProviderError,
    OllamaResponseError,
)
from plugrag.infrastructure.llms.ollama_generation_provider import (
    OllamaGenerationProvider,
)

__all__ = [
    "OllamaConfig",
    "OllamaConnectionError",
    "OllamaGenerationProvider",
    "OllamaHTTPError",
    "OllamaProviderError",
    "OllamaResponseError",
]
