"""
Base abstractions and shared data models
for vector store implementations.

Supported backends:
- Pinecone
- PostgreSQL (pgvector)
- extensible to FAISS, Weaviate, Qdrant

Design principles:
- chunk-level vectors (chunk_uid)
- backend-agnostic contract
- explicit, predictable behavior
- metadata-first design
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


# ============================================================
# Data Models
# ============================================================

@dataclass(frozen=True)
class VectorSearchResult:
    """
    Single vector search hit.
    """

    id: str
    score: float
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class VectorSearchResponse:
    """
    Wrapper for vector search results.
    """

    results: List[VectorSearchResult]

    @property
    def ids(self) -> List[str]:
        return [r.id for r in self.results]

    @property
    def scores(self) -> List[float]:
        return [r.score for r in self.results]


# ============================================================
# Abstract Vector Store
# ============================================================

class VectorStore(ABC):
    """
    Abstract base class for vector stores.

    All implementations MUST follow:
    - vector_id   : chunk_uid (string, globally unique)
    - vector      : dense embedding vector
    - metadata    : JSON-serializable dictionary
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.index_name: Optional[str] = config.get("index_name")

        if not self.index_name:
            raise ValueError("`index_name` must be provided in vector store config")

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    @abstractmethod
    def create_index(self) -> None:
        """
        Create the vector index if it does not exist.
        Must be idempotent.
        """
        pass

    @abstractmethod
    def delete_index(self) -> None:
        """
        Delete the entire vector index.
        Use with caution.
        """
        pass

    # --------------------------------------------------------
    # Write operations
    # --------------------------------------------------------

    @abstractmethod
    def upsert(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        """
        Insert or update vectors.

        Args:
            ids        : sequence of chunk_uid
            vectors    : sequence of embedding vectors
            metadatas  : optional sequence of metadata dicts
        """
        pass

    @abstractmethod
    def delete(self, ids: Sequence[str]) -> None:
        """
        Delete vectors by id.
        """
        pass

    # --------------------------------------------------------
    # Read operations
    # --------------------------------------------------------

    @abstractmethod
    def query(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> VectorSearchResponse:
        """
        Perform similarity search.

        Args:
            query_vector : embedding vector
            top_k        : number of nearest neighbors
            filter       : metadata-based filter

        Returns:
            VectorSearchResponse
        """
        pass

    # --------------------------------------------------------
    # Metrics & Health
    # --------------------------------------------------------

    @abstractmethod
    def count(self) -> int:
        """
        Return total number of vectors in the index.
        """
        pass

    def health_check(self) -> bool:
        """
        Lightweight connectivity and readiness check.
        """
        try:
            _ = self.count()
            return True
        except Exception:
            return False
