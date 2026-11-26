"""Utilities for splitting documents into overlapping text chunks."""

import re
from uuid import UUID

from nexus_ai.models import (
    ChunkingConfig,
    DocumentChunk,
    MetadataValue,
    TokenChunkingConfig,
)
from nexus_ai.services.document_structure import extract_structured_paragraphs
from nexus_ai.services.interfaces import OffsetAwareTokenCounter

_SENTENCE_END_PATTERN = re.compile(r"""[.!?]+["')\]]*(?=\s|$)""")


def _find_sentence_boundaries(text: str) -> list[int]:
    """Find sentence-ending positions in the original text."""
    return [match.end() for match in _SENTENCE_END_PATTERN.finditer(text)]


def _find_chunk_end(
    text: str,
    start: int,
    chunk_size: int,
    boundaries: list[int],
) -> int:
    """Find a chunk end, preferring the last sentence boundary that fits."""
    maximum_end = min(start + chunk_size, len(text))

    if maximum_end == len(text):
        return maximum_end

    sentence_candidates = [
        boundary for boundary in boundaries if start < boundary <= maximum_end
    ]

    if sentence_candidates:
        return sentence_candidates[-1]

    whitespace_end = text.rfind(" ", start, maximum_end + 1)

    if whitespace_end > start:
        return whitespace_end

    return maximum_end


def _build_chunk_metadata(
    metadata: dict[str, MetadataValue] | None,
    section_path: tuple[str, ...] = (),
    heading_level: int | None = None,
) -> dict[str, MetadataValue]:
    """Build chunk metadata while preserving caller-provided values."""
    chunk_metadata = dict(metadata or {})
    chunk_metadata.update(
        {
            "heading": section_path[-1] if section_path else "",
            "heading_level": heading_level or 0,
            "section_path": list(section_path),
        }
    )
    return chunk_metadata


def chunk_document(
    text: str,
    document_id: UUID,
    config: ChunkingConfig | None = None,
    metadata: dict[str, MetadataValue] | None = None,
) -> list[DocumentChunk]:
    """Split documents into overlapping, sentence-aware text chunks."""
    if not text or not text.strip():
        return []

    settings = config or ChunkingConfig()
    boundaries = _find_sentence_boundaries(text)

    chunks: list[DocumentChunk] = []
    start = 0

    while start < len(text):
        end = _find_chunk_end(
            text,
            start,
            settings.chunk_size,
            boundaries,
        )

        raw_content = text[start:end]
        content = raw_content.strip()

        if content:
            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            content_start = start + leading_whitespace
            content_end = content_start + len(content)

            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    content=content,
                    chunk_index=len(chunks),
                    start_char=content_start,
                    end_char=content_end,
                    metadata=dict(metadata or {}),
                )
            )

        if end == len(text):
            break

        next_start = end - settings.chunk_overlap

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def _get_token_boundaries(offsets: list[int], text_length: int) -> list[int]:
    """Return unique, valid character boundaries from token offsets."""
    return sorted({offset for offset in offsets if 0 < offset <= text_length})


def _find_token_chunk_end(
    text: str,
    start: int,
    boundaries: list[int],
    token_counter: OffsetAwareTokenCounter,
    max_tokens: int,
    sentence_boundaries: list[int],
) -> int:
    """Find the furthest valid token boundary within the token limit."""
    valid_ends = [
        boundary
        for boundary in boundaries
        if boundary > start
        and token_counter.count_tokens(text[start:boundary]) <= max_tokens
    ]

    if not valid_ends:
        next_char_end = start + 1

        if next_char_end <= len(text):
            minimum_tokens = token_counter.count_tokens(text[start:next_char_end])

            if minimum_tokens > max_tokens:
                raise ValueError(
                    f"A single character at position {start} requires "
                    f"{minimum_tokens} tokens, exceeding max_tokens={max_tokens}. "
                    "Increase max_tokens to support this character."
                )

        raise ValueError(
            "Unable to create a chunk within max_tokens using token boundaries"
        )

    maximum_end = valid_ends[-1]

    sentence_candidates = [
        boundary for boundary in sentence_boundaries if boundary in valid_ends
    ]

    if sentence_candidates:
        return sentence_candidates[-1]

    whitespace_candidates = [
        boundary for boundary in valid_ends if text[boundary - 1].isspace()
    ]

    if whitespace_candidates:
        return whitespace_candidates[-1]

    return maximum_end


def _find_token_overlap_start(
    text: str,
    start: int,
    end: int,
    boundaries: list[int],
    token_counter: OffsetAwareTokenCounter,
    overlap_tokens: int,
) -> int:
    """Find the largest available overlap within the configured token limit."""
    if overlap_tokens == 0:
        return end

    best_start = end
    best_overlap_count = 0

    for candidate in boundaries:
        if candidate <= start or candidate >= end:
            continue

        overlap_count = token_counter.count_tokens(text[candidate:end])

        if best_overlap_count < overlap_count <= overlap_tokens:
            best_start = candidate
            best_overlap_count = overlap_count

    return best_start


def chunk_document_by_tokens(
    text: str,
    document_id: UUID,
    token_counter: OffsetAwareTokenCounter,
    config: TokenChunkingConfig | None = None,
    metadata: dict[str, MetadataValue] | None = None,
) -> list[DocumentChunk]:
    """Split a document into overlapping chunks with a token limit."""
    if not text or not text.strip():
        return []

    settings = config or TokenChunkingConfig()

    # Get token offsets from the original document.
    _, offsets = token_counter.encode_with_offsets(text)

    boundaries = _get_token_boundaries(offsets, len(text))

    if len(text) not in boundaries:
        boundaries.append(len(text))

    sentence_boundaries = _find_sentence_boundaries(text)

    chunks: list[DocumentChunk] = []
    start = 0

    while start < len(text):
        # Find the largest valid chunk that respects max_tokens.
        end = _find_token_chunk_end(
            text=text,
            start=start,
            boundaries=boundaries,
            token_counter=token_counter,
            max_tokens=settings.max_tokens,
            sentence_boundaries=sentence_boundaries,
        )

        raw_content = text[start:end]
        content = raw_content.strip()

        if content:
            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            content_start = start + leading_whitespace
            content_end = content_start + len(content)

            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    content=content,
                    chunk_index=len(chunks),
                    start_char=content_start,
                    end_char=content_end,
                    metadata=dict(metadata or {}),
                )
            )

        # Stop when the entire document has been processed.
        if end == len(text):
            break

        # Calculate overlap using the current chunk's actual text.
        next_start = _find_token_overlap_start(
            text=text,
            start=start,
            end=end,
            boundaries=boundaries,
            token_counter=token_counter,
            overlap_tokens=settings.overlap_tokens,
        )

        # Protect against infinite loops and invalid boundaries.
        if next_start <= start or next_start >= end:
            next_start = end

        start = next_start

    return chunks


def chunk_document_by_structure(
    text: str,
    document_id: UUID,
    config: ChunkingConfig | None = None,
    metadata: dict[str, MetadataValue] | None = None,
) -> list[DocumentChunk]:
    """Split a Markdown document using paragraphs and section hierarchy."""
    if not text or not text.strip():
        return []

    settings = config or ChunkingConfig()
    paragraphs = extract_structured_paragraphs(text)

    chunks: list[DocumentChunk] = []
    current_paragraphs = []
    current_size = 0

    def create_chunk(paragraph_group: list) -> None:
        """Create a chunk from paragraphs belonging to the same section."""
        if not paragraph_group:
            return

        first = paragraph_group[0]
        last = paragraph_group[-1]

        content = "\n\n".join(paragraph.content for paragraph in paragraph_group)

        chunks.append(
            DocumentChunk(
                document_id=document_id,
                content=content,
                chunk_index=len(chunks),
                start_char=first.start_char,
                end_char=last.end_char,
                metadata=_build_chunk_metadata(
                    metadata=metadata,
                    section_path=first.section_path,
                    heading_level=first.heading_level,
                ),
            )
        )

    def split_oversized_paragraph(paragraph) -> None:
        """Split a paragraph that exceeds chunk size using sentence boundaries."""
        paragraph_text = paragraph.content
        paragraph_length = len(paragraph_text)
        boundaries = _find_sentence_boundaries(paragraph_text)

        start = 0

        while start < paragraph_length:
            end = _find_chunk_end(
                text=paragraph_text,
                start=start,
                chunk_size=settings.chunk_size,
                boundaries=boundaries,
            )

            raw_content = paragraph_text[start:end]
            content = raw_content.strip()

            if content:
                leading_whitespace = len(raw_content) - len(raw_content.lstrip())
                content_start = start + leading_whitespace
                content_end = content_start + len(content)

                chunks.append(
                    DocumentChunk(
                        document_id=document_id,
                        content=content,
                        chunk_index=len(chunks),
                        start_char=paragraph.start_char + content_start,
                        end_char=paragraph.start_char + content_end,
                        metadata=_build_chunk_metadata(
                            metadata=metadata,
                            section_path=paragraph.section_path,
                            heading_level=paragraph.heading_level,
                        ),
                    )
                )

            if end >= paragraph_length:
                break

            next_start = end - settings.chunk_overlap

            if next_start <= start:
                next_start = end

            start = next_start

    for paragraph in paragraphs:
        paragraph_size = len(paragraph.content)

        if paragraph_size > settings.chunk_size:
            create_chunk(current_paragraphs)
            current_paragraphs = []
            current_size = 0

            split_oversized_paragraph(paragraph)
            continue

        same_section = (
            not current_paragraphs
            or paragraph.section_path == current_paragraphs[0].section_path
        )

        exceeds_chunk_size = current_size + 2 + paragraph_size > settings.chunk_size

        if current_paragraphs and (not same_section or exceeds_chunk_size):
            create_chunk(current_paragraphs)
            current_paragraphs = []
            current_size = 0

        current_paragraphs.append(paragraph)
        current_size += paragraph_size

        if len(current_paragraphs) > 1:
            current_size += 2

    create_chunk(current_paragraphs)

    return chunks
