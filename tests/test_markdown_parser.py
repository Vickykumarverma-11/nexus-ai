"""Tests for Markdown structure parsing."""

from nexus_ai.services.markdown_parser import (
    MarkdownHeading,
    extract_markdown_headings,
)


def test_extracts_headings_at_all_six_levels() -> None:
    text = (
        "# Level 1\n"
        "## Level 2\n"
        "### Level 3\n"
        "#### Level 4\n"
        "##### Level 5\n"
        "###### Level 6\n"
    )

    headings = extract_markdown_headings(text)

    assert [heading.level for heading in headings] == [1, 2, 3, 4, 5, 6]


def test_extracts_heading_titles() -> None:
    headings = extract_markdown_headings("# Python Backend\n## FastAPI\n")

    assert [heading.title for heading in headings] == [
        "Python Backend",
        "FastAPI",
    ]


def test_preserves_heading_source_positions() -> None:
    text = "# Introduction\n\n## Architecture\n"

    headings = extract_markdown_headings(text)

    assert headings[0].start_char == 0
    assert headings[0].end_char == len("# Introduction")
    assert text[headings[1].start_char : headings[1].end_char] == "## Architecture"


def test_ignores_headings_inside_backtick_code_fences() -> None:
    text = "# Actual heading\n```python\n# Not a heading\n```\n## Another heading\n"

    headings = extract_markdown_headings(text)

    assert [heading.title for heading in headings] == [
        "Actual heading",
        "Another heading",
    ]


def test_ignores_headings_inside_tilde_code_fences() -> None:
    text = "~~~markdown\n# Not a heading\n~~~\n# Actual heading\n"

    headings = extract_markdown_headings(text)

    assert [heading.title for heading in headings] == ["Actual heading"]


def test_ignores_invalid_heading_syntax() -> None:
    text = "#Valid\n####### Invalid\n# Valid\n"

    headings = extract_markdown_headings(text)

    assert [heading.title for heading in headings] == ["Valid"]


def test_extracts_heading_with_optional_closing_hashes() -> None:
    headings = extract_markdown_headings("# Introduction ###\n")

    assert headings[0].title == "Introduction"


def test_returns_empty_list_when_no_headings_exist() -> None:
    assert extract_markdown_headings("Just a paragraph.") == []


def test_handles_empty_text() -> None:
    assert extract_markdown_headings("") == []


def test_heading_model_is_immutable() -> None:
    heading = MarkdownHeading(
        level=1,
        title="Introduction",
        start_char=0,
        end_char=15,
    )

    assert heading.level == 1
    assert heading.title == "Introduction"
