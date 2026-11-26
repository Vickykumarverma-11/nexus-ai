"""Tests for document chunking."""

from uuid import uuid4

import pytest

from nexus_ai.models import ChunkingConfig, TokenChunkingConfig
from nexus_ai.services.document_chunker import (
    chunk_document,
    chunk_document_by_structure,
    chunk_document_by_tokens,
)
from nexus_ai.services.token_counting import TiktokenCounter


def test_chunk_document_splits_text_into_fixed_size_chunks() -> None:
    document_id = uuid4()

    chunks = chunk_document(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        document_id,
        ChunkingConfig(chunk_size=10, chunk_overlap=0),
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCDEFGHIJ",
        "KLMNOPQRST",
        "UVWXYZ",
    ]


def test_chunk_document_preserves_overlap() -> None:
    chunks = chunk_document(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        uuid4(),
        ChunkingConfig(chunk_size=10, chunk_overlap=3),
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCDEFGHIJ",
        "HIJKLMNOPQ",
        "OPQRSTUVWX",
        "VWXYZ",
    ]


def test_chunk_document_preserves_sequential_indexes() -> None:
    chunks = chunk_document(
        "ABCDEFGHIJKLMNO",
        uuid4(),
        ChunkingConfig(chunk_size=5, chunk_overlap=1),
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_document_preserves_document_id() -> None:
    document_id = uuid4()

    chunks = chunk_document(
        "Some document content",
        document_id,
        ChunkingConfig(chunk_size=10, chunk_overlap=0),
    )

    assert all(chunk.document_id == document_id for chunk in chunks)


def test_chunk_document_preserves_character_offsets() -> None:
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=10, chunk_overlap=3),
    )

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_document_returns_empty_list_for_empty_text() -> None:
    assert chunk_document("", uuid4()) == []


def test_chunk_document_returns_empty_list_for_whitespace() -> None:
    assert chunk_document("   \n\t  ", uuid4()) == []


def test_chunk_document_returns_single_chunk_for_short_text() -> None:
    text = "Short document"

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=100, chunk_overlap=20),
    )

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len(text)


def test_chunk_document_adjusts_offsets_for_boundary_whitespace() -> None:
    text = "  Hello World  "

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=8, chunk_overlap=0),
    )

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_document_prefers_sentence_boundaries() -> None:
    text = "First sentence. Second sentence. Third sentence."

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=35, chunk_overlap=0),
    )

    assert [chunk.content for chunk in chunks] == [
        "First sentence. Second sentence.",
        "Third sentence.",
    ]


def test_chunk_document_splits_oversized_sentence() -> None:
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=10, chunk_overlap=0),
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCDEFGHIJ",
        "KLMNOPQRST",
        "UVWXYZ",
    ]


def test_chunk_document_preserves_offsets_for_sentence_chunks() -> None:
    text = "First sentence. Second sentence. Third sentence."

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=35, chunk_overlap=0),
    )

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_document_handles_text_without_sentence_punctuation() -> None:
    text = "This is a document without sentence punctuation"

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=20, chunk_overlap=0),
    )

    assert "".join(chunk.content for chunk in chunks).replace(" ", "") == (
        text.replace(" ", "")
    )


def test_chunk_document_handles_unicode_sentences() -> None:
    text = "नमस्ते दुनिया। यह एक परीक्षण है।"

    chunks = chunk_document(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=25, chunk_overlap=0),
    )

    assert chunks
    assert all(
        text[chunk.start_char : chunk.end_char] == chunk.content for chunk in chunks
    )


def test_chunk_document_preserves_source_metadata() -> None:
    metadata = {
        "source": "report.pdf",
        "page_number": 2,
        "section": "Introduction",
    }

    chunks = chunk_document(
        "First sentence. Second sentence.",
        uuid4(),
        ChunkingConfig(chunk_size=15, chunk_overlap=0),
        metadata=metadata,
    )

    assert len(chunks) > 1
    assert all(chunk.metadata == metadata for chunk in chunks)


def test_chunk_document_uses_empty_metadata_by_default() -> None:
    chunks = chunk_document(
        "A sample document.",
        uuid4(),
        ChunkingConfig(chunk_size=100, chunk_overlap=0),
    )

    assert len(chunks) == 1
    assert chunks[0].metadata == {}


def test_chunk_document_preserves_metadata_with_overlap() -> None:
    metadata = {"source": "notes.txt", "page_number": 1}

    chunks = chunk_document(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        uuid4(),
        ChunkingConfig(chunk_size=10, chunk_overlap=3),
        metadata=metadata,
    )

    assert len(chunks) == 4
    assert all(chunk.metadata == metadata for chunk in chunks)


def test_chunk_document_by_tokens_respects_max_tokens() -> None:
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    assert len(chunks) > 1
    assert all(counter.count_tokens(chunk.content) <= 8 for chunk in chunks)


def test_chunk_document_by_tokens_preserves_character_offsets() -> None:
    text = "First sentence. Second sentence. Third sentence."
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_document_by_tokens_handles_unicode() -> None:
    text = "Hello दुनिया! नमस्ते. AI processes documents 📄."
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    assert chunks
    assert all(
        text[chunk.start_char : chunk.end_char] == chunk.content for chunk in chunks
    )
    assert all(counter.count_tokens(chunk.content) <= 8 for chunk in chunks)


def test_chunk_document_by_tokens_returns_empty_for_empty_text() -> None:
    chunks = chunk_document_by_tokens(
        "",
        uuid4(),
        TiktokenCounter(),
    )

    assert chunks == []


def test_chunk_document_by_tokens_preserves_metadata() -> None:
    metadata = {"source": "report.pdf", "page_number": 2}
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        "First sentence. Second sentence. Third sentence.",
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
        metadata=metadata,
    )

    assert chunks
    assert all(chunk.metadata == metadata for chunk in chunks)


def test_chunk_document_by_tokens_preserves_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(50))
    counter = TiktokenCounter()
    overlap_tokens = 5

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=15, overlap_tokens=overlap_tokens),
    )

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:], strict=False):
        overlap_text = text[current.start_char : previous.end_char]

        assert overlap_text
        assert counter.count_tokens(overlap_text) <= overlap_tokens


def test_chunk_document_by_tokens_handles_long_documents() -> None:
    text = "This is a long document with multiple sentences. " * 200
    counter = TiktokenCounter()
    config = TokenChunkingConfig(max_tokens=40, overlap_tokens=5)

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        config,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert counter.count_tokens(chunk.content) <= config.max_tokens
        assert text[chunk.start_char : chunk.end_char] == chunk.content

    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.start_char > previous.start_char
        assert current.start_char < previous.end_char


def test_chunk_document_by_tokens_handles_whitespace_heavy_text() -> None:
    text = "  \n\t First sentence.   Second sentence. \n Third sentence.  "
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    assert chunks

    for chunk in chunks:
        assert chunk.content == chunk.content.strip()
        assert text[chunk.start_char : chunk.end_char] == chunk.content
        assert counter.count_tokens(chunk.content) <= 8


def test_chunk_document_by_tokens_preserves_word_coverage_without_overlap() -> None:
    text = (
        "Artificial intelligence processes documents. "
        "Retrieval systems search relevant information. "
        "Language models generate useful answers."
    )
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    original_words = text.split()
    chunk_words = " ".join(chunk.content for chunk in chunks).split()

    assert chunk_words == original_words


def test_chunk_document_by_tokens_preserves_chunking_invariants() -> None:
    text = " ".join(f"Document{i} contains useful information." for i in range(100))
    counter = TiktokenCounter()
    config = TokenChunkingConfig(max_tokens=30, overlap_tokens=5)

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        config,
    )

    assert chunks

    for index, chunk in enumerate(chunks):
        # Every chunk must respect the token limit.
        assert counter.count_tokens(chunk.content) <= config.max_tokens

        # Offsets must point to the exact original content.
        assert text[chunk.start_char : chunk.end_char] == chunk.content

        # Chunk indexes must remain sequential.
        assert chunk.chunk_index == index

        if index > 0:
            previous = chunks[index - 1]

            # Chunks must move forward through the document.
            assert chunk.start_char > previous.start_char

            # Chunks must not leave gaps in source coverage.
            assert chunk.start_char <= previous.end_char

            # Overlap must respect the configured limit.
            overlap = text[chunk.start_char : previous.end_char]
            assert counter.count_tokens(overlap) <= config.overlap_tokens


@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते दुनिया",
        "📄📄📄",
    ],
)
def test_chunk_document_by_tokens_rejects_impossible_unicode_limit(
    text: str,
) -> None:
    import pytest

    counter = TiktokenCounter()

    with pytest.raises(ValueError, match="Increase max_tokens"):
        chunk_document_by_tokens(
            text,
            uuid4(),
            counter,
            TokenChunkingConfig(max_tokens=1, overlap_tokens=0),
        )


@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते दुनिया",
        "📄📄📄",
    ],
)
def test_chunk_document_by_tokens_handles_unicode_with_sufficient_budget(
    text: str,
) -> None:
    counter = TiktokenCounter()

    chunks = chunk_document_by_tokens(
        text,
        uuid4(),
        counter,
        TokenChunkingConfig(max_tokens=8, overlap_tokens=0),
    )

    assert chunks

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content
        assert counter.count_tokens(chunk.content) <= 8


def test_chunk_document_by_structure_preserves_section_metadata() -> None:
    text = (
        "# Python Backend\n\n"
        "Introduction to Python.\n\n"
        "## FastAPI\n\n"
        "FastAPI builds APIs.\n"
    )

    chunks = chunk_document_by_structure(text, uuid4())

    assert len(chunks) == 2
    assert chunks[0].metadata["section_path"] == ["Python Backend"]
    assert chunks[1].metadata["section_path"] == ["Python Backend", "FastAPI"]
    assert chunks[1].metadata["heading"] == "FastAPI"
    assert chunks[1].metadata["heading_level"] == 2


def test_chunk_document_by_structure_combines_adjacent_paragraphs() -> None:
    text = "# Introduction\n\nFirst paragraph.\n\nSecond paragraph."

    chunks = chunk_document_by_structure(
        text,
        uuid4(),
        ChunkingConfig(chunk_size=100, chunk_overlap=0),
    )

    assert len(chunks) == 1
    assert chunks[0].content == "First paragraph.\n\nSecond paragraph."


def test_chunk_document_by_structure_preserves_source_offsets() -> None:
    text = "# Introduction\n\nFirst paragraph.\n\nSecond paragraph."

    chunks = chunk_document_by_structure(text, uuid4())

    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_document_by_structure_preserves_user_metadata() -> None:
    chunks = chunk_document_by_structure(
        "# Introduction\n\nSome content.",
        uuid4(),
        metadata={"source": "report.md", "page_number": 2},
    )

    assert chunks[0].metadata["source"] == "report.md"
    assert chunks[0].metadata["page_number"] == 2


def test_chunk_document_by_structure_returns_empty_for_empty_text() -> None:
    assert chunk_document_by_structure("", uuid4()) == []
