"""Utilities for normalizing extracted document text."""

import unicodedata


def normalize_text(text: str) -> str:
    """Normalize Unicode, line endings, and whitespace in document text."""
    text = unicodedata.normalize("NFC", text)

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove control characters except newline and tab.
    text = "".join(
        char for char in text if char in "\n\t" or unicodedata.category(char) != "Cc"
    )

    # Normalize horizontal whitespace without joining separate lines.
    lines = [" ".join(line.split()) for line in text.split("\n")]

    # Remove blank lines at the beginning and end.
    return "\n".join(lines).strip()


def count_characters(text: str) -> int:
    """Return the number of Unicode code points in text."""
    return len(text)


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in text."""
    return len(text.split())


def count_utf8_bytes(text: str) -> int:
    """Return the number of bytes needed to encode text as UTF-8."""
    return len(text.encode("utf-8"))


def estimate_token_count(text: str) -> int:
    """Return a rough token estimate, not an exact model token count."""
    if not text.strip():
        return 0

    return max(1, len(text) // 4)
