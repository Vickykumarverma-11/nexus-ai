"""Utilities for extracting document structure."""

from dataclasses import dataclass

from nexus_ai.services.markdown_parser import extract_markdown_headings


@dataclass(frozen=True, slots=True)
class DocumentParagraph:
    """A paragraph with its original source positions."""

    content: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class StructuredParagraph:
    """A paragraph associated with its Markdown section hierarchy."""

    content: str
    start_char: int
    end_char: int
    heading_level: int | None
    section_path: tuple[str, ...]


def extract_paragraphs(text: str) -> list[DocumentParagraph]:
    """Extract non-empty paragraphs while preserving source offsets."""
    paragraphs: list[DocumentParagraph] = []
    paragraph_start: int | None = None
    offset = 0

    for line in text.splitlines(keepends=True):
        content = line.strip()

        if content:
            if paragraph_start is None:
                leading_whitespace = len(line) - len(line.lstrip())
                paragraph_start = offset + leading_whitespace
        elif paragraph_start is not None:
            previous_content = text[paragraph_start:offset].rstrip()
            paragraph_end = paragraph_start + len(previous_content)

            if previous_content:
                paragraphs.append(
                    DocumentParagraph(
                        content=previous_content,
                        start_char=paragraph_start,
                        end_char=paragraph_end,
                    )
                )

            paragraph_start = None

        offset += len(line)

    if paragraph_start is not None:
        previous_content = text[paragraph_start:].rstrip()
        paragraph_end = paragraph_start + len(previous_content)

        if previous_content:
            paragraphs.append(
                DocumentParagraph(
                    content=previous_content,
                    start_char=paragraph_start,
                    end_char=paragraph_end,
                )
            )

    return paragraphs


def extract_structured_paragraphs(text: str) -> list[StructuredParagraph]:
    """Extract paragraphs with their Markdown heading hierarchy."""
    if not text or not text.strip():
        return []

    headings = {
        heading.start_char: heading for heading in extract_markdown_headings(text)
    }

    section_stack: list[tuple[int, str]] = []
    structured_paragraphs: list[StructuredParagraph] = []

    paragraph_start: int | None = None
    fence_marker: str | None = None
    fence_length = 0
    offset = 0

    def flush_paragraph(end: int) -> None:
        nonlocal paragraph_start

        if paragraph_start is None:
            return

        content = text[paragraph_start:end].rstrip()

        if content:
            structured_paragraphs.append(
                StructuredParagraph(
                    content=content,
                    start_char=paragraph_start,
                    end_char=paragraph_start + len(content),
                    heading_level=section_stack[-1][0] if section_stack else None,
                    section_path=tuple(title for _, title in section_stack),
                )
            )

        paragraph_start = None

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip(" ")
        indentation = len(line) - len(stripped)

        # Detect fenced code blocks.
        is_fence_line = indentation <= 3 and stripped.startswith(("```", "~~~"))

        if fence_marker is not None:
            if is_fence_line and stripped[0] == fence_marker:
                marker_length = len(stripped) - len(stripped.lstrip(fence_marker))
                remainder = stripped[marker_length:].strip()

                if marker_length >= fence_length and not remainder:
                    fence_marker = None
                    fence_length = 0

            offset += len(line)
            continue

        if is_fence_line:
            marker = stripped[0]
            marker_length = len(stripped) - len(stripped.lstrip(marker))

            if marker_length >= 3:
                flush_paragraph(offset)
                fence_marker = marker
                fence_length = marker_length
                offset += len(line)
                continue

        # Update the heading hierarchy and exclude heading lines.
        heading = headings.get(offset)

        if heading is not None:
            flush_paragraph(offset)

            while section_stack and section_stack[-1][0] >= heading.level:
                section_stack.pop()

            section_stack.append((heading.level, heading.title))
            offset += len(line)
            continue

        # Blank lines separate paragraphs.
        if not line.strip():
            flush_paragraph(offset)
            offset += len(line)
            continue

        # Start a new paragraph when necessary.
        if paragraph_start is None:
            paragraph_start = offset + len(line) - len(line.lstrip())

        offset += len(line)

    flush_paragraph(len(text))

    return structured_paragraphs
