"""Utilities for parsing Markdown document structure."""

import re
from dataclasses import dataclass

_ATX_HEADING_PATTERN = re.compile(r"^( {0,3})(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


@dataclass(frozen=True, slots=True)
class MarkdownHeading:
    """A Markdown heading with its level and source position."""

    level: int
    title: str
    start_char: int
    end_char: int


def extract_markdown_headings(text: str) -> list[MarkdownHeading]:
    """Extract ATX Markdown headings outside fenced code blocks."""
    headings: list[MarkdownHeading] = []
    offset = 0
    fence_marker: str | None = None
    fence_length = 0

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip(" ")

        if len(line) - len(stripped) <= 3 and stripped.startswith(("```", "~~~")):
            marker = stripped[0]
            marker_length = len(stripped) - len(stripped.lstrip(marker))

            if fence_marker is None:
                fence_marker = marker
                fence_length = marker_length
            elif marker == fence_marker and marker_length >= fence_length:
                fence_marker = None
                fence_length = 0

            offset += len(line)
            continue

        if fence_marker is None:
            match = _ATX_HEADING_PATTERN.match(line.rstrip("\r\n"))

            if match and not match.group(1).endswith("\\"):
                title = match.group(3).strip()

                if title:
                    headings.append(
                        MarkdownHeading(
                            level=len(match.group(2)),
                            title=title,
                            start_char=offset,
                            end_char=offset + len(line.rstrip("\r\n")),
                        )
                    )

        offset += len(line)

    return headings
