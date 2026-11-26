"""Reusable file and path utilities."""

import hashlib
import re
from pathlib import Path

from nexus_ai.exceptions import NexusAIError

ALLOWED_DOCUMENT_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".docx"})

_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class FileValidationError(NexusAIError):
    """Raised when a filename, extension, or path is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="file_validation_error")


def validate_file_extension(
    filename: str,
    *,
    allowed_extensions: frozenset[str] = ALLOWED_DOCUMENT_EXTENSIONS,
) -> str:
    """Validate a file extension and return it in lowercase."""
    extension = Path(filename).suffix.lower()
    normalized_extensions = {item.lower() for item in allowed_extensions}

    if not extension or extension not in normalized_extensions:
        raise FileValidationError(
            f"Unsupported file extension: {extension or '(none)'}"
        )

    return extension


def sanitize_filename(filename: str) -> str:
    """Create a conservative filename from untrusted input."""
    name = Path(filename).name
    sanitized = _SAFE_FILENAME_PATTERN.sub("_", name).strip("._-")

    if not sanitized or sanitized in {".", ".."}:
        raise FileValidationError("Filename is empty or invalid")

    return sanitized


def resolve_safe_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename under a base directory without traversal."""
    base = base_dir.resolve()
    safe_name = sanitize_filename(filename)
    candidate = (base / safe_name).resolve()

    if not candidate.is_relative_to(base):
        raise FileValidationError("Path must remain inside the base directory")

    return candidate


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file using chunked reads."""
    if not file_path.is_file():
        raise FileValidationError("File does not exist or is not a regular file")

    sha256 = hashlib.sha256()

    try:
        with file_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)
    except OSError as exc:
        raise FileValidationError(
            "Unable to read file for checksum calculation"
        ) from exc

    return sha256.hexdigest()
