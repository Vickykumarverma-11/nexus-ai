"""Token counting implementations."""

import tiktoken

from nexus_ai.services.interfaces import TokenCounter
from nexus_ai.text_utils import estimate_token_count


class ApproximateTokenCounter(TokenCounter):
    """Estimate token counts using a character-based heuristic."""

    def count_tokens(self, text: str) -> int:
        """Return an approximate token count."""
        return estimate_token_count(text)


class TiktokenCounter(TokenCounter):
    """Count tokens using a configured tiktoken encoding."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        """Initialize the tokenizer with a supported encoding."""
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except ValueError as exc:
            raise ValueError(f"Unsupported tiktoken encoding: {encoding_name}") from exc

    def count_tokens(self, text: str) -> int:
        """Return the exact token count for the configured encoding."""
        if not text:
            return 0

        return len(self._encoding.encode(text))

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[int]]:
        """Return token IDs and their corresponding character offsets."""
        if not text:
            return [], []

        tokens = self._encoding.encode(text)
        decoded_text, offsets = self._encoding.decode_with_offsets(tokens)

        if decoded_text != text:
            raise ValueError("Token decoding did not preserve the original text")

        return tokens, offsets
