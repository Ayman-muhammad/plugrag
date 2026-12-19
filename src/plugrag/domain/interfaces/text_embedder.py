
"""
Text embedding provider contract.

This module defines the domain-level abstraction for converting text
into numerical vectors.

The domain does not depend on a particular embedding library, model,
inference server, or external API.

Infrastructure adapters implement this Protocol. Application services
depend only on this contract.

Examples of possible implementations:
    - SentenceTransformerEmbedder
    - OllamaEmbedder
    - RemoteAPIEmbedder
"""

from typing import Protocol


class TextEmbedder(Protocol):
    """
    Structural contract for text embedding providers.

    An implementation must accept a batch of text strings and return
    one numerical vector for each input string.

    Important contract guarantees:
        1. Output order must match input order.
        2. The number of output vectors must equal the number of inputs.
        3. Every vector must have the same dimensionality.
        4. Every vector must contain finite numerical values.
        5. The implementation must raise an exception when embedding
           cannot be completed successfully.

    Detailed output validation is also performed by the application
    service. This contract describes expected provider behavior rather
    than trusting an implementation blindly.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate an embedding vector for every supplied text.

        Args:
            texts: Non-empty list of text strings.

        Returns:
            A list of numerical vectors in the same order as the inputs.

        Raises:
            ValueError: If the input is invalid or cannot be embedded.
            RuntimeError: If the underlying embedding provider fails.
        """
        ...
