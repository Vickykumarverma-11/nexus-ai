"""Tests for file and path utilities."""

import hashlib
from pathlib import Path

import pytest

from nexus_ai.exceptions import NexusAIError
from nexus_ai.file_utils import (
    FileValidationError,
    calculate_sha256,
    resolve_safe_path,
    sanitize_filename,
    validate_file_extension,
)


def test_validate_file_extension_returns_lowercase() -> None:
    assert validate_file_extension("report.PDF") == ".pdf"


def test_validate_file_extension_rejects_unsupported_type() -> None:
    with pytest.raises(FileValidationError):
        validate_file_extension("payload.exe")


def test_file_validation_error_uses_shared_error_contract() -> None:
    error = FileValidationError("Invalid file")

    assert isinstance(error, NexusAIError)
    assert error.code == "file_validation_error"


def test_sanitize_filename_removes_directory_components() -> None:
    assert sanitize_filename("../../report.pdf") == "report.pdf"


def test_sanitize_filename_rejects_empty_name() -> None:
    with pytest.raises(FileValidationError):
        sanitize_filename("...")


def test_resolve_safe_path_keeps_file_inside_base(
    tmp_path: Path,
) -> None:
    result = resolve_safe_path(tmp_path, "report.pdf")

    assert result == tmp_path.resolve() / "report.pdf"
    assert result.is_relative_to(tmp_path.resolve())


def test_validate_file_extension_rejects_missing_extension() -> None:
    with pytest.raises(FileValidationError):
        validate_file_extension("README")


def test_validate_file_extension_supports_custom_allowlist() -> None:
    assert (
        validate_file_extension(
            "notes.csv",
            allowed_extensions=frozenset({".csv"}),
        )
        == ".csv"
    )


def test_sanitize_filename_replaces_unsafe_characters() -> None:
    assert sanitize_filename("my report @2026.pdf") == "my_report_2026.pdf"


def test_sanitize_filename_rejects_path_only_input() -> None:
    with pytest.raises(FileValidationError):
        sanitize_filename("../")


def test_calculate_sha256_returns_correct_checksum(tmp_path: Path) -> None:
    file_path = tmp_path / "report.txt"
    content = b"Hello Nexus AI"
    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(file_path) == expected


def test_calculate_sha256_handles_empty_file(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(b"")

    expected = hashlib.sha256(b"").hexdigest()

    assert calculate_sha256(file_path) == expected


def test_calculate_sha256_handles_large_file(tmp_path: Path) -> None:
    file_path = tmp_path / "large.txt"
    content = b"A" * (2 * 1024 * 1024)
    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(file_path) == expected


def test_calculate_sha256_rejects_missing_file(tmp_path: Path) -> None:
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileValidationError):
        calculate_sha256(file_path)


def test_calculate_sha256_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(FileValidationError):
        calculate_sha256(tmp_path)
