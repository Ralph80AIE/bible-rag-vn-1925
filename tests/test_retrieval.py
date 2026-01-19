"""
test_retrieval.py (v2)

Unit tests for retrieval layer:
- SemanticSearchV2
- SimpleReranker

Design principles:
- chunk is the embedding unit
- VectorStore is backend-agnostic
- no verse / sentence dependency
"""

import pytest
import numpy as np

from src.retrieval.semantic_search_v2 import SemanticSearchV2
from src.retrieval.reranker import SimpleReranker
from src.vector_store.base import (
    VectorStore,
    VectorSearchResult,
    VectorSearchResponse,
)


# =========================================================
# Fake Vector Store (In-Memory, Contract-Correct)
# =========================================================

class FakeVectorStore(VectorStore):
    def __init__(self, vectors):
        super().__init__(config={"index_name": "fake-index"})
        self._vectors = vectors

    # ---- lifecycle (noop) ----
    def create_index(self) -> None:
        pass

    def delete_index(self) -> None:
        pass

    # ---- write ops (noop) ----
    def upsert(self, ids, vectors, metadatas=None) -> None:
        pass

    def delete(self, ids) -> None:
        pass

    # ---- read ops ----
    def query(
        self,
        query_vector,
        top_k=5,
        filter=None,
    ) -> VectorSearchResponse:
        results = []

        for item in self._vectors:
            # metadata filtering
            if filter:
                if any(
                    item["metadata"].get(k) != v
                    for k, v in filter.items()
                ):
                    continue

            score = float(
                np.dot(query_vector, item["vector"])
                / (
                    np.linalg.norm(query_vector)
                    * np.linalg.norm(item["vector"])
                )
            )

            results.append(
                VectorSearchResult(
                    id=item["id"],
                    score=score,
                    metadata=item["metadata"],
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return VectorSearchResponse(results=results[:top_k])

    def count(self) -> int:
        return len(self._vectors)


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def fake_embeddings():
    return [
        {
            "id": "chunk_1",
            "vector": np.array([1.0, 0.0, 0.0]),
            "metadata": {
                "chunk_uid": "chunk_1",
                "story_uid": "STORY_001",
                "chunk_index": 0,
                "book": "Genesis",
            },
        },
        {
            "id": "chunk_2",
            "vector": np.array([0.9, 0.1, 0.0]),
            "metadata": {
                "chunk_uid": "chunk_2",
                "story_uid": "STORY_001",
                "chunk_index": 1,
                "book": "Genesis",
            },
        },
        {
            "id": "chunk_3",
            "vector": np.array([0.0, 1.0, 0.0]),
            "metadata": {
                "chunk_uid": "chunk_3",
                "story_uid": "STORY_002",
                "chunk_index": 0,
                "book": "Exodus",
            },
        },
    ]


@pytest.fixture
def fake_vector_store(fake_embeddings):
    return FakeVectorStore(fake_embeddings)


@pytest.fixture
def semantic_search(fake_vector_store):
    return SemanticSearchV2(
        vector_store=fake_vector_store,
        top_k=2,
    )


@pytest.fixture
def reranker():
    return SimpleReranker()


# =========================================================
# SemanticSearchV2 Tests
# =========================================================

def test_semantic_search_basic(semantic_search):
    query_vector = np.array([1.0, 0.0, 0.0])

    results = semantic_search.search(query_vector)

    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]


def test_semantic_search_returns_metadata(semantic_search):
    query_vector = np.array([1.0, 0.0, 0.0])

    results = semantic_search.search(query_vector)

    for r in results:
        assert "metadata" in r
        assert "chunk_uid" in r["metadata"]
        assert "story_uid" in r["metadata"]
        assert "chunk_index" in r["metadata"]


def test_semantic_search_with_filter(semantic_search):
    query_vector = np.array([1.0, 0.0, 0.0])

    results = semantic_search.search(
        query_vector=query_vector,
        filter={"book": "Genesis"},
    )

    assert len(results) == 2
    for r in results:
        assert r["metadata"]["book"] == "Genesis"


def test_semantic_search_filter_excludes_all(semantic_search):
    query_vector = np.array([1.0, 0.0, 0.0])

    results = semantic_search.search(
        query_vector=query_vector,
        filter={"book": "NonExistent"},
    )

    assert results == []


# =========================================================
# Reranker Tests
# =========================================================

def test_reranker_preserves_order_when_scores_equal(reranker):
    results = [
        {"id": "a", "score": 0.9, "metadata": {}},
        {"id": "b", "score": 0.9, "metadata": {}},
    ]

    reranked = reranker.rerank("test query", results)

    assert reranked[0]["id"] == "a"
    assert reranked[1]["id"] == "b"


def test_reranker_returns_subset(reranker):
    results = [
        {"id": "a", "score": 0.9, "metadata": {}},
        {"id": "b", "score": 0.8, "metadata": {}},
        {"id": "c", "score": 0.7, "metadata": {}},
    ]

    reranked = reranker.rerank(
        query="test",
        results=results,
        top_k=2,
    )

    assert len(reranked) == 2


# =========================================================
# Integration Test (Search → Rerank)
# =========================================================

def test_search_then_rerank(semantic_search, reranker):
    query_vector = np.array([1.0, 0.0, 0.0])

    results = semantic_search.search(query_vector)
    reranked = reranker.rerank(
        query="đức chúa trời",
        results=results,
    )

    assert len(reranked) <= len(results)
    assert reranked[0]["score"] >= reranked[-1]["score"]
