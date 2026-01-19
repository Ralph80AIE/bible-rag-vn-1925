"""
test_pipeline_smoke.py (v2)

End-to-end smoke test for the new RAG pipeline architecture.

Goals:
- Verify sentence → chunk → embedding → vector store → retrieval → RAG flow
- No external dependencies (DB, Pinecone, LLM)
- Validate interface compatibility and data flow
"""

import numpy as np
import pytest

from src.preprocessing.normalizer import TextNormalizer
from src.preprocessing.chunker import SentenceChunker
from src.preprocessing.metadata_builder_v2 import MetadataBuilderV2
from src.retrieval.semantic_search_v2 import SemanticSearchV2
from src.rag.context_builder import ContextBuilder
from src.vector_store.base import VectorStore, VectorSearchResult
from src.rag.answer_generator import AnswerGenerator


# =========================================================
# Fake Components
# =========================================================

class FakeEmbedder:
    model_name = "fake-embedder-v1"
    embedding_dim = 3

    def embed_batch(self, texts):
        vectors = []
        for t in texts:
            v = np.array([
                float(len(t)),
                float(len(t)) / 10.0,
                1.0
            ])
            v = v / np.linalg.norm(v)
            vectors.append(v.tolist())
        return vectors

    def embed_query(self, text):
        return self.embed_batch([text])[0]


class InMemoryVectorStore(VectorStore):
    def __init__(self):
        super().__init__(config={"index_name": "in-memory"})
        self._data = {}

    def create_index(self):
        return None

    def delete_index(self):
        self._data.clear()

    def upsert(self, ids, vectors, metadatas=None):
        for i, vid in enumerate(ids):
            self._data[vid] = {
                "vector": np.array(vectors[i]),
                "metadata": metadatas[i] if metadatas else {}
            }

    def delete(self, ids):
        for vid in ids:
            self._data.pop(vid, None)

    def query(self, query_vector, top_k=5, filter=None):
        results = []

        q = np.array(query_vector)

        for vid, item in self._data.items():
            if filter:
                for k, v in filter.items():
                    if item["metadata"].get(k) != v:
                        break
                else:
                    pass
                continue

            v = item["vector"]
            score = float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v)))

            results.append(
                VectorSearchResult(
                    id=vid,
                    score=score,
                    metadata=item["metadata"]
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)

        return type(
            "VectorSearchResponse",
            (),
            {"results": results[:top_k]}
        )()

    def count(self):
        return len(self._data)


class FakeAnswerGenerator(AnswerGenerator):
    def generate_answer(self, question, retrieved_chunks):
        return {
            "answer": f"[FAKE ANSWER] {question}",
            "used_context": retrieved_chunks,
            "context_size": len(retrieved_chunks),
        }


# =========================================================
# Smoke Test
# =========================================================

def test_pipeline_smoke_v2():
    # -----------------------------------------------------
    # Input (as if loaded from PostgreSQL)
    # -----------------------------------------------------
    sentence = {
        "sentence_uid": "SENT_001",
        "story_uid": "STORY_GEN_001",
        "sentence_index": 1,
        "text": "Ban đầu Đức Chúa Trời dựng nên trời đất."
    }

    # -----------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------
    normalizer = TextNormalizer()
    chunker = SentenceChunker(max_tokens=8)
    metadata_builder = MetadataBuilderV2(
        chunk_strategy="semantic_v1"
    )

    clean_text = normalizer.normalize(sentence["text"])
    chunks = chunker.chunk(clean_text)

    assert chunks, "Chunking failed"

    # -----------------------------------------------------
    # Embedding + Indexing
    # -----------------------------------------------------
    embedder = FakeEmbedder()
    vector_store = InMemoryVectorStore()

    chunk_texts = [c["chunk_text"] for c in chunks]
    vectors = embedder.embed_batch(chunk_texts)

    metadatas = [
        metadata_builder.build(
            sentence_uid=sentence["sentence_uid"],
            story_uid=sentence["story_uid"],
            sentence_index=sentence["sentence_index"],
            chunk=c,
        )
        for c in chunks
    ]

    chunk_ids = [m["chunk_uid"] for m in metadatas]

    vector_store.upsert(
        ids=chunk_ids,
        vectors=vectors,
        metadatas=metadatas
    )

    assert vector_store.count() == len(chunks)

    # -----------------------------------------------------
    # Retrieval
    # -----------------------------------------------------
    semantic_search = SemanticSearchV2(
        vector_store=vector_store,
        top_k=3
    )

    query_vector = embedder.embed_query("đức chúa trời")

    response = semantic_search.search(
        query_vector=query_vector
    )

    assert response, "Semantic search returned no results"

    # -----------------------------------------------------
    # RAG (minimal)
    # -----------------------------------------------------
    context_builder = ContextBuilder()
    context = context_builder.build_context(response)

    answer_generator = FakeAnswerGenerator(
        llm=None,
        prompt_manager=None,
        context_builder=context_builder,
        answer_prompt_key="dummy",
        fallback_prompt_key="dummy",
    )

    result = answer_generator.generate_answer(
        question="Đức Chúa Trời là ai?",
        retrieved_chunks=response
    )

    # -----------------------------------------------------
    # Assertions (Smoke)
    # -----------------------------------------------------
    assert "answer" in result
    assert "[FAKE ANSWER]" in result["answer"]
    assert result["context_size"] > 0
