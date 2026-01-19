"""
pgvector (PostgreSQL) vector store implementation.

Implements VectorStore abstract interface.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import psycopg2
import psycopg2.extras

from src.vector_store.base import (
    VectorStore,
    VectorSearchResult,
    VectorSearchResponse,
)


# ============================================================
# pgvector Vector Store
# ============================================================

class PgVectorStore(VectorStore):
    """
    PostgreSQL + pgvector backend.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)

        self.dsn: str = config["dsn"]
        self.table_name: str = config.get("table_name", "vector_index")
        self.dimension: int = config["dimension"]
        self.metric: str = config.get("metric", "cosine")  # cosine | inner_product

        self._conn = psycopg2.connect(self.dsn)
        self._conn.autocommit = True

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def create_index(self) -> None:
        """
        Create table and vector index if not exists.
        """
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id TEXT PRIMARY KEY,
                    embedding VECTOR({self.dimension}),
                    metadata JSONB
                );
                """
            )

            if self.metric == "cosine":
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding
                    ON {self.table_name}
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                    """
                )
            elif self.metric == "inner_product":
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding
                    ON {self.table_name}
                    USING ivfflat (embedding vector_ip_ops)
                    WITH (lists = 100);
                    """
                )
            else:
                raise ValueError(f"Unsupported metric: {self.metric}")

            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.table_name}_metadata
                ON {self.table_name}
                USING GIN (metadata);
                """
            )

    def delete_index(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.table_name};")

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
            records.append(
                (
                    ids[i],
                    vector,
                    metadatas[i] if metadatas else None,
                )
            )

        with self._conn.cursor() as cur:
            psycopg2.extras.execute_batch(
                cur,
                f"""
                INSERT INTO {self.table_name} (id, embedding, metadata)
                VALUES (%s, %s, %s)
                ON CONFLICT (id)
                DO UPDATE SET
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata;
                """,
                records,
            )

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return

        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                DELETE FROM {self.table_name}
                WHERE id = ANY(%s);
                """,
                (list(ids),),
            )

    # --------------------------------------------------------
    # Read operations
    # --------------------------------------------------------

    def query(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> VectorSearchResponse:
        where_clauses = []
        params: List[Any] = [list(query_vector)]

        if filter:
            for key, value in filter.items():
                where_clauses.append("metadata ->> %s = %s")
                params.extend([key, str(value)])

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        if self.metric == "cosine":
            score_expr = "1 - (embedding <=> %s)"
            order_expr = "embedding <=> %s"
            params.append(list(query_vector))
        elif self.metric == "inner_product":
            score_expr = "(embedding <#> %s)"
            order_expr = "embedding <#> %s"
            params.append(list(query_vector))
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

        sql = f"""
            SELECT
                id,
                {score_expr} AS score,
                metadata
            FROM {self.table_name}
            {where_sql}
            ORDER BY {order_expr}
            LIMIT {top_k};
        """

        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        results = [
            VectorSearchResult(
                id=row[0],
                score=float(row[1]),
                metadata=row[2] or {},
            )
            for row in rows
        ]

        return VectorSearchResponse(results=results)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
            return int(cur.fetchone()[0])
