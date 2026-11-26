"""Tests for document structure extraction."""

from nexus_ai.services.document_structure import (
    extract_paragraphs,
    extract_structured_paragraphs,
)


def test_extracts_multiple_paragraphs() -> None:
    text = "First paragraph.\n\nSecond paragraph."

    paragraphs = extract_paragraphs(text)

    assert [paragraph.content for paragraph in paragraphs] == [
        "First paragraph.",
        "Second paragraph.",
    ]


def test_preserves_original_character_offsets() -> None:
    text = "First paragraph.\n\nSecond paragraph."

    paragraphs = extract_paragraphs(text)

    for paragraph in paragraphs:
        assert text[paragraph.start_char : paragraph.end_char] == paragraph.content


def test_ignores_empty_lines_and_whitespace() -> None:
    text = "\n\nFirst paragraph.\n  \n\nSecond paragraph.\n"

    paragraphs = extract_paragraphs(text)

    assert [paragraph.content for paragraph in paragraphs] == [
        "First paragraph.",
        "Second paragraph.",
    ]


def test_handles_single_paragraph() -> None:
    paragraphs = extract_paragraphs("A single paragraph.")

    assert len(paragraphs) == 1
    assert paragraphs[0].content == "A single paragraph."


def test_returns_empty_for_empty_text() -> None:
    assert extract_paragraphs("") == []


def test_returns_empty_for_whitespace_only_text() -> None:
    assert extract_paragraphs("  \n \t\n") == []


def test_preserves_multiline_paragraph() -> None:
    text = "This is line one.\nThis is line two."

    paragraphs = extract_paragraphs(text)

    assert len(paragraphs) == 1
    assert paragraphs[0].content == text


def test_handles_unicode_paragraphs() -> None:
    text = "नमस्ते दुनिया।\n\nHello 📄."

    paragraphs = extract_paragraphs(text)

    assert [paragraph.content for paragraph in paragraphs] == [
        "नमस्ते दुनिया।",
        "Hello 📄.",
    ]


def test_extracts_paragraphs_with_heading_hierarchy() -> None:
    text = (
        "# Python Backend\n\n"
        "Python is a programming language.\n\n"
        "## FastAPI\n\n"
        "FastAPI builds APIs.\n\n"
        "### Dependency Injection\n\n"
        "It manages dependencies.\n\n"
        "## PostgreSQL\n\n"
        "PostgreSQL is a relational database."
    )

    paragraphs = extract_structured_paragraphs(text)

    assert [paragraph.content for paragraph in paragraphs] == [
        "Python is a programming language.",
        "FastAPI builds APIs.",
        "It manages dependencies.",
        "PostgreSQL is a relational database.",
    ]

    assert [paragraph.section_path for paragraph in paragraphs] == [
        ("Python Backend",),
        ("Python Backend", "FastAPI"),
        ("Python Backend", "FastAPI", "Dependency Injection"),
        ("Python Backend", "PostgreSQL"),
    ]


def test_paragraphs_without_headings_have_empty_section_path() -> None:
    paragraphs = extract_structured_paragraphs("First paragraph.\n\nSecond paragraph.")

    assert all(not paragraph.section_path for paragraph in paragraphs)
    assert all(paragraph.heading_level is None for paragraph in paragraphs)


def test_heading_hierarchy_handles_skipped_levels() -> None:
    text = "# Root\n\n## Child\n\n#### Deep child\n\nContent."

    paragraphs = extract_structured_paragraphs(text)

    assert paragraphs[0].section_path == (
        "Root",
        "Child",
        "Deep child",
    )


def test_preserves_original_paragraph_offsets() -> None:
    text = "# Introduction\n\nSome useful content."

    paragraphs = extract_structured_paragraphs(text)

    for paragraph in paragraphs:
        assert text[paragraph.start_char : paragraph.end_char] == paragraph.content


def test_ignores_headings_inside_fenced_code_blocks() -> None:
    text = "# Python\n\n```markdown\n## Not a real section\n```\n\nActual paragraph."

    paragraphs = extract_structured_paragraphs(text)

    assert len(paragraphs) == 1
    assert paragraphs[0].section_path == ("Python",)
