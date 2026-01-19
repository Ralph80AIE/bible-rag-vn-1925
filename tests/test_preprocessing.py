"""
test_preprocessing.py (v2)

Unit tests for preprocessing pipeline:
- TextNormalizer
- SentenceChunker
- MetadataBuilderV2

Design assumptions:
- story_uid is logical retrieval unit
- chunk is embedding unit
- verse is NOT used
"""

import pytest

from src.preprocessing.normalizer import TextNormalizer
from src.preprocessing.chunker import SentenceChunker
from src.preprocessing.metadata_builder_v2 import MetadataBuilderV2
from src.core.models import SentenceRecord, Chunk


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def sample_sentence_record() -> SentenceRecord:
    return SentenceRecord(
        sentence_uid="SENT_001",
        story_uid="STORY_GENESIS_001",
        sentence_index=1,
        text_raw="Đức Chúa Trời dựng nên trời đất.",
        language_code="vi",
        translation_code="1925",
        book_name_en="Genesis",
        book_group_name_en="Pentateuch",
        chapter_no=1,
        story_order=1,
    )


@pytest.fixture
def normalizer() -> TextNormalizer:
    return TextNormalizer(
        lowercase=True,
        remove_extra_spaces=True,
    )


@pytest.fixture
def chunker() -> SentenceChunker:
    return SentenceChunker(
        max_tokens=16,
        overlap_tokens=0,
    )


@pytest.fixture
def metadata_builder() -> MetadataBuilderV2:
    return MetadataBuilderV2(
        embedding_scope="sentence_chunk",
        pipeline_version="test",
    )


# =========================================================
# TextNormalizer Tests
# =========================================================

def test_text_normalizer_basic(normalizer, sample_sentence_record):
    normalized = normalizer.normalize(sample_sentence_record.text_raw)

    assert isinstance(normalized, str)
    assert normalized == "đức chúa trời dựng nên trời đất."


def test_text_normalizer_idempotent(normalizer):
    text = "  Xin   Chào   Thế   Giới  "
    first = normalizer.normalize(text)
    second = normalizer.normalize(first)

    assert first == second


# =========================================================
# SentenceChunker Tests
# =========================================================

def test_chunker_single_chunk(chunker):
    sentence = "Đức Chúa Trời dựng nên trời đất."
    chunks = chunker.chunk(sentence)

    assert isinstance(chunks, list)
    assert len(chunks) == 1
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].chunk_index == 0
    assert isinstance(chunks[0].chunk_text, str)


def test_chunker_multiple_chunks():
    chunker = SentenceChunker(max_tokens=4, overlap_tokens=0)
    sentence = "Đức Chúa Trời dựng nên trời đất và muôn vật."

    chunks = chunker.chunk(sentence)

    assert len(chunks) >= 2

    for i, c in enumerate(chunks):
        assert isinstance(c, Chunk)
        assert c.chunk_index == i
        assert isinstance(c.chunk_text, str)


def test_chunker_preserves_order(chunker):
    sentence = "Một hai ba bốn năm sáu bảy tám"
    chunks = chunker.chunk(sentence)

    indices = [c.chunk_index for c in chunks]
    assert indices == sorted(indices)


# =========================================================
# MetadataBuilderV2 Tests
# =========================================================

def test_metadata_builder_structure(
    metadata_builder,
    sample_sentence_record,
):
    chunk = Chunk(
        chunk_uid="CHUNK_001",
        chunk_index=0,
        chunk_text="đức chúa trời dựng nên trời đất.",
        token_count=6,
    )

    metadata = metadata_builder.build(
        sentence_record=sample_sentence_record,
        chunk=chunk,
        embedding_model="test-model",
    )

    # Required fields
    assert metadata["sentence_uid"] == sample_sentence_record.sentence_uid
    assert metadata["story_uid"] == sample_sentence_record.story_uid
    assert metadata["chunk_uid"] == chunk.chunk_uid
    assert metadata["chunk_index"] == 0
    assert metadata["embedding_model"] == "test-model"
    assert metadata["embedding_scope"] == "sentence_chunk"
    assert metadata["pipeline_version"] == "test"

    # Ensure NO verse-related metadata
    assert "verse" not in metadata
    assert "verse_no" not in metadata


# =========================================================
# Integration Test (Preprocessing Flow)
# =========================================================

def test_full_preprocessing_flow(
    normalizer,
    chunker,
    metadata_builder,
    sample_sentence_record,
):
    # Normalize
    text_clean = normalizer.normalize(sample_sentence_record.text_raw)
    assert text_clean

    # Chunk
    chunks = chunker.chunk(text_clean)
    assert len(chunks) >= 1

    # Metadata
    metadatas = [
        metadata_builder.build(
            sentence_record=sample_sentence_record,
            chunk=c,
            embedding_model="unit-test-model",
        )
        for c in chunks
    ]

    assert len(metadatas) == len(chunks)

    for md in metadatas:
        assert md["sentence_uid"] == sample_sentence_record.sentence_uid
        assert md["story_uid"] == sample_sentence_record.story_uid
        assert "chunk_uid" in md
        assert "chunk_index" in md
        assert md["embedding_scope"] == "sentence_chunk"
