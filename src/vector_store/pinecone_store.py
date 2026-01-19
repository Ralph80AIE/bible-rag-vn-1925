"""
Pinecone vector store implementation.

Implements VectorStore abstract interface.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pinecone import Pinecone, ServerlessSpec

from src.vector_store.base import (
    VectorStore,
    VectorSearchResult,
    VectorSearchResponse,
)


# ============================================================
# Pinecone Vector Store
# ============================================================

class PineconeVectorStore(VectorStore):
    """
    Pinecone-backed vector store.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)

        self.api_key: str = config["api_key"]
        self.environment: Optional[str] = config.get("environment")

        self.dimension: int = config["dimension"]
        self.metric: str = config.get("metric", "cosine")

        # optional
        self.cloud: str = config.get("cloud", "aws")
        self.region: str = config.get("region", "us-east-1")

        self._client = Pinecone(api_key=self.api_key)
        self._index = None

    # --------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------

    def _get_index(self):
        if self._index is None:
            self._index = self._client.Index(self.index_name)
        return self._index

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def create_index(self) -> None:
        """
        Create Pinecone index if not exists (idempotent).
        """
        existing_indexes = self._client.list_indexes().names()

        if self.index_name in existing_indexes:
            return

        self._client.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(
                cloud=self.cloud,
                region=self.region,
            ),
        )

    def delete_index(self) -> None:
        """
        Delete entire Pinecone index.
        """
        self._client.delete_index(self.index_name)
        self._index = None

    # --------------------------------------------------------
    # Write operations
    # --------------------------------------------------------

    def upsert(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have same length")

        if metadatas and len(metadatas) != len(ids):
            raise ValueError("metadatas must match ids length")

        records = []
        for i, vector in enumerate(vectors):
            record = {
                "id": ids[i],
                "values": vector,
            }
            if metadatas:
                record["metadata"] = metadatas[i]
            records.append(record)

        self._get_index().upsert(vectors=records)

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        self._get_index().delete(ids=list(ids))

    # --------------------------------------------------------
    # Read operations
    # --------------------------------------------------------

    def query(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> VectorSearchResponse:
        response = self._get_index().query(
            vector=list(query_vector),
            top_k=top_k,
            include_metadata=True,
            filter=filter,
        )

        results: List[VectorSearchResult] = []
        for match in response.matches or []:
            results.append(
                VectorSearchResult(
                    id=match.id,
                    score=float(match.score),
                    metadata=match.metadata or {},
                )
            )

        return VectorSearchResponse(results=results)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    def count(self) -> int:
        stats = self._get_index().describe_index_stats()
        return int(stats.get("total_vector_count", 0))
