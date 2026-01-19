# src/retrieval/semantic_search_v2.py

from __future__ import annotations
from typing import List, Dict, Optional
from dataclasses import dataclass

from src.embedding.embedder import Embedder
from src.vector_store.base import VectorStore
from src.data.filters import MetadataFilter


# =========================
# Search Result Contract
# =========================

@dataclass
class SearchResult:
    chunk_id: str
    score: float
    chunk_text: str
    metadata: Dict


# =========================
# Semantic Search v2
# =========================

class SemanticSearchV2:
    """
    Semantic retrieval layer.

    Responsibilities:
    - Embed user query
    - Execute vector search
    - Apply metadata filters
    - Normalize results
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 10,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

    # -------------------------
    # Public API
    # -------------------------

    def search(
        self,
        query: str,
        filters: Optional[MetadataFilter] = None,
    ) -> List[SearchResult]:
        """
        Perform semantic search.

        Args:
            query: user question
            filters: metadata-based constraints

        Returns:
            List[SearchResult]
        """

        query_vector = self.embedder.embed_query(query)

        raw_results = self.vector_store.search(
            vector=query_vector,
            top_k=self.top_k,
            metadata_filter=filters.to_dict() if filters else None,
        )

        return self._normalize_results(raw_results)

    # -------------------------
    # Internal
    # -------------------------

    def _normalize_results(self, raw_results: List[Dict]) -> List[SearchResult]:
        """
        Convert backend-specific results into SearchResult objects.
        """

        results: List[SearchResult] = []

        for item in raw_results:
            results.append(
                SearchResult(
                    chunk_id=item["id"],
                    score=item["score"],
                    chunk_text=item["metadata"].get("chunk_text", ""),
                    metadata=item["metadata"],
                )
            )

        return results
