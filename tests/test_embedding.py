"""
test_embedding.py (v2)

Unit tests for embedding layer:
- EmbeddingModel
- EmbeddingVersion

Design assumptions:
- Input unit: Chunk.chunk_text (string)
- Output: dense vector (fixed dimension)
- Batch embedding supported
- No dependency on verse / sentence structure
"""

import pytest
import numpy as np

from src.embedding.embedder import EmbeddingModel
from src.embedding.embedding_version import EmbeddingVersion
from src.core.models import Chunk


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture(scope="session")
def embedder():
    """
    Lightweight real embedding model.
    In CI, this may be replaced by a mock.
    """
    return EmbeddingModel(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=8,
    )


@pytest.fixture
def sample_chunks():
    return [
        Chunk(
            chunk_uid="CHUNK_001",
            chunk_index=0,
            chunk_text="đức chúa trời dựng nên trời đất.",
            token_count=6,
        ),
        Chunk(
            chunk_uid="CHUNK_002",
            chunk_index=1,
            chunk_text="ban đầu có lời.",
            token_count=4,
        ),
        Chunk(
            chunk_uid="CHUNK_003",
            chunk_index=2,
            chunk_text="ánh sáng soi trong tối tăm.",
            token_count=6,
        ),
    ]


# =========================================================
# EmbeddingModel – Contract Tests
# =========================================================

def test_embed_single_chunk(embedder):
    chunk = Chunk(
        chunk_uid="CHUNK_TEST",
        chunk_index=0,
        chunk_text="xin chào thế giới",
        token_count=4,
    )

    vector = embedder.embed_batch([chunk.chunk_text])[0]

    assert isinstance(vector, (list, np.ndarray))
    assert len(vector) == embedder.embedding_dim


def test_embed_batch_chunks(embedder, sample_chunks):
    texts = [c.chunk_text for c in sample_chunks]
    vectors = embedder.embed_batch(texts)

    assert len(vectors) == len(sample_chunks)

    for v in vectors:
        assert isinstance(v, (list, np.ndarray))
        assert len(v) == embedder.embedding_dim


def test_embedding_dimension_consistency(embedder, sample_chunks):
    texts = [c.chunk_text for c in sample_chunks]
    vectors = embedder.embed_batch(texts)

    dims = {len(v) for v in vectors}
    assert dims == {embedder.embedding_dim}


def test_empty_input_returns_empty(embedder):
    vectors = embedder.embed_batch([])
    assert vectors == []


def test_embedding_is_deterministic(embedder):
    """
    Same input text → cosine similarity ~ 1
    """
    text = "đức chúa trời dựng nên trời đất."

    v1 = embedder.embed_batch([text])[0]
    v2 = embedder.embed_batch([text])[0]

    cosine_sim = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

    assert cosine_sim > 0.999


# =========================================================
# EmbeddingVersion Tests
# =========================================================

def test_embedding_version_string():
    version = EmbeddingVersion(
        model_name="test-model",
        preprocessing_version="v2",
        chunking_version="v2",
    )

    version_str = version.version_string()

    assert isinstance(version_str, str)
    assert "test-model" in version_str
    assert "v2" in version_str


def test_embedding_version_hash_stability():
    v1 = EmbeddingVersion(
        model_name="model-A",
        preprocessing_version="v2",
        chunking_version="v2",
    )

    v2 = EmbeddingVersion(
        model_name="model-A",
        preprocessing_version="v2",
        chunking_version="v2",
    )

    assert v1.hash() == v2.hash()


def test_embedding_version_hash_changes_on_model_change():
    v1 = EmbeddingVersion(
        model_name="model-A",
        preprocessing_version="v2",
        chunking_version="v2",
    )

    v2 = EmbeddingVersion(
        model_name="model-B",
        preprocessing_version="v2",
        chunking_version="v2",
    )

    assert v1.hash() != v2.hash()


# =========================================================
# Integration Test (Chunk → Embedding)
# =========================================================

def test_chunk_to_embedding_flow(embedder):
    chunks = [
        Chunk(
            chunk_uid="CHUNK_10",
            chunk_index=0,
            chunk_text="ban đầu có lời",
            token_count=4,
        ),
        Chunk(
            chunk_uid="CHUNK_11",
            chunk_index=1,
            chunk_text="lời ở cùng đức chúa trời",
            token_count=6,
        ),
    ]

    texts = [c.chunk_text for c in chunks]
    vectors = embedder.embed_batch(texts)

    assert len(vectors) == len(chunks)

    for v in vectors:
        assert len(v) == embedder.embedding_dim
