"""
query_pipeline.py (v2)

Pure semantic retrieval pipeline for Vietnamese Bible (1925).

Responsibilities:
- Embed query
- Perform vector similarity search
- Optional metadata filtering
- Return ranked chunks with metadata

NO:
- LLM
- RAG
- Prompt
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from src.core.logger import get_logger
from src.embedding.embedder import EmbeddingModel
from src.vector_store.base import VectorStore, VectorSearchResult
from src.retrieval.semantic_search_v2 import SemanticSearchV2
from src.data.repository import BibleRepository


logger = get_logger(__name__)


# =========================================================
# Output data structure
# =========================================================

@dataclass
class SemanticSearchResult:
    chunk_id: str
    score: float
    chunk_text: str
    metadata: Dict[str, Any]


# =========================================================
# Query Pipeline v2
# =========================================================

class QueryPipelineV2:
    """
    Semantic-only query pipeline (no RAG).
    """

    def __init__(
        self,
        embedder: EmbeddingModel,
        vector_store: VectorStore,
        repository: BibleRepository,
        top_k: int = 10,
    ):
        self.embedder = embedder
        self.repository = repository

        self.semantic_search = SemanticSearchV2(
            vector_store=vector_store,
            top_k=top_k,
        )

    # -----------------------------------------------------
    # Public API
    # -----------------------------------------------------

    def run(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SemanticSearchResult]:
        """
        Execute semantic search.

        Args:
            query: user query text
            filter: metadata filters (book, testament, chapter, story...)

        Returns:
            Ranked list of SemanticSearchResult
        """

        logger.info("Running semantic query pipeline")

        # 1. Embed query
        query_vector = self.embedder.embed_query(query)

        # 2. Vector search
        response = self.semantic_search.search(
            query_vector=query_vector,
            filter=filter,
        )

        if not response:
            return []

        # 3. Hydrate chunk texts from repository
        chunk_ids = [r["id"] for r in response]

        chunk_text_map = (
            self.repository.get_chunk_texts_by_ids(
                chunk_ids
            )
        )

        # 4. Assemble results
        results: List[SemanticSearchResult] = []

        for r in response:
            chunk_id = r["id"]

            results.append(
                SemanticSearchResult(
                    chunk_id=chunk_id,
                    score=r["score"],
                    chunk_text=chunk_text_map.get(
                        chunk_id, ""
                    ),
                    metadata=r["metadata"],
                )
            )

        return results
