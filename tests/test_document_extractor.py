"""Tests for document text extraction."""

from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter

from nexus_ai.services.document_extractor import (
    DocumentExtractionError,
    extract_text,
)


def test_extract_text_file(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello\n\nWorld", encoding="utf-8")

    assert extract_text(file_path) == "Hello\n\nWorld"


def test_extract_markdown_file(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.md"
    file_path.write_text("# Introduction\n\nHello world", encoding="utf-8")

    assert extract_text(file_path) == "# Introduction\n\nHello world"


def test_extract_docx_file(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")
    document.save(file_path)

    assert extract_text(file_path) == "First paragraph\n\nSecond paragraph"


def test_extract_pdf_file(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with file_path.open("wb") as file:
        writer.write(file)

    with pytest.raises(
        DocumentExtractionError,
        match="no extractable text",
    ):
        extract_text(file_path)


def test_reject_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentExtractionError, match="does not exist"):
        extract_text(tmp_path / "missing.txt")


def test_reject_unsupported_file(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.csv"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(DocumentExtractionError, match="Unsupported"):
        extract_text(file_path)


def test_reject_empty_document(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_text("   \n  ", encoding="utf-8")

    with pytest.raises(DocumentExtractionError, match="no extractable text"):
        extract_text(file_path)


def test_extract_pdf_text_from_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"mock pdf content")

    class FakePage:
        def __init__(self, content: str) -> None:
            self.content = content

        def extract_text(self) -> str:
            return self.content

    class FakePdfReader:
        def __init__(self, path: Path) -> None:
            self.is_encrypted = False
            self.pages = [
                FakePage("First page text."),
                FakePage("Second page text."),
            ]

    monkeypatch.setattr(
        "nexus_ai.services.document_extractor.PdfReader",
        FakePdfReader,
    )

    result = extract_text(file_path)

    assert result == "First page text.\n\nSecond page text."
