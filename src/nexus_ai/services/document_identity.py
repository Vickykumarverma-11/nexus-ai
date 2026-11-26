"""Document identity and duplicate comparison utilities."""

import re

_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


def normalize_sha256(checksum: str) -> str:
    """Validate and normalize a SHA-256 checksum."""
    normalized = checksum.strip().lower()

    if not _SHA256_PATTERN.fullmatch(normalized):
        raise ValueError("Checksum must be a valid 64-character SHA-256 hash.")

    return normalized


def are_documents_identical(
    first_checksum: str,
    second_checksum: str,
) -> bool:
    """Return whether two documents have identical content checksums."""
    first = normalize_sha256(first_checksum)
    second = normalize_sha256(second_checksum)

    return first == second
