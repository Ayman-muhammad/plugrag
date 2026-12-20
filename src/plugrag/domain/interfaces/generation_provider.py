"""
Provider-independent text-generation interface.

The domain defines the capability required by the application without
depending on Ollama, an SDK, HTTP transport or another infrastructure
implementation.
"""

from __future__ import annotations

from typing import Protocol

from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import GenerationResponse


class GenerationProvider(Protocol):
    """
    Contract implemented by text-generation infrastructure adapters.

    Implementations must:

    - Accept a validated GenerationRequest.
    - Return a normalized GenerationResponse.
    - Report the actual model identifier when the provider supplies it.
    - Preserve partial output when generation is incomplete.
    - Represent unavailable token usage as None.
    - Raise an ordinary exception when generation cannot be completed
      into a valid normalized response.

    The interface does not prescribe transport, authentication,
    model-loading strategy, retry behaviour or provider configuration.
    Those decisions belong to infrastructure.

    Implementations must not silently claim successful completion when
    the underlying provider reports an incomplete generation.
    """

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """
        Generate text from a provider-independent request.

        Args:
            request: Validated generation input.

        Returns:
            A normalized generation response.

        Raises:
            Exception:
                An implementation-specific exception when the provider
                cannot fulfil the request or returns an invalid response.

        Implementations should use specific exception types rather than
        deliberately raising the base Exception class.
        """
        ...
