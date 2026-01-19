"""
health_check.py

System health check for Bible RAG pipeline.

Checks:
- Config loading
- Vector store connectivity
- Embedding model load
- (Optional) PostgreSQL connectivity

Exit codes:
- 0: healthy
- 1: unhealthy
"""

import sys
import logging

from src.core.config_loader import load_yaml_config
from src.embedding.embedder import EmbeddingModel
from src.vector_store.pinecone_store import PineconeVectorStore
from src.vector_store.pgvector_store import PGVectorStore


# =========================================================
# Logging
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# =========================================================
# Helpers
# =========================================================

def fail(message: str):
    logger.error(message)
    sys.exit(1)


# =========================================================
# Health Checks
# =========================================================

def check_config():
    logger.info("Checking configuration files")

    try:
        load_yaml_config("config/vector_store.yaml")
        load_yaml_config("config/embedding.yaml")
        load_yaml_config("config/database.yaml")
    except Exception as e:
        fail(f"Config check failed: {e}")

    logger.info("Configuration check OK")


def check_vector_store():
    logger.info("Checking vector store")

    vector_config = load_yaml_config("config/vector_store.yaml")
    backend = vector_config.get("backend")

    try:
        if backend == "pinecone":
            store = PineconeVectorStore(vector_config["pinecone"])
        elif backend == "pgvector":
            store = PGVectorStore(vector_config["pgvector"])
        else:
            fail(f"Unsupported vector store backend: {backend}")

        if not store.index_exists():
            fail(f"Vector index '{store.index_name}' does not exist")

        stats = store.describe_index()
        logger.info(f"Vector index '{store.index_name}' reachable")
        logger.info(f"Vector index stats: {stats}")

    except Exception as e:
        fail(f"Vector store check failed: {e}")


def check_embedding_model():
    logger.info("Checking embedding model")

    embedding_config = load_yaml_config("config/embedding.yaml")

    try:
        embedder = EmbeddingModel(
            model_name=embedding_config["model_name"],
            batch_size=1
        )

        # dry run
        vectors = embedder.embed_batch(["health check"])
        if not vectors or len(vectors[0]) != embedder.embedding_dim:
            fail("Embedding model returned invalid vector")

        logger.info(
            f"Embedding model '{embedder.model_name}' loaded "
            f"(dim={embedder.embedding_dim})"
        )

    except Exception as e:
        fail(f"Embedding model check failed: {e}")


def check_postgres():
    """
    Optional check.
    Uncomment if you want DB health included.
    """
    try:
        from src.data.postgres_loader import get_postgres_connection
        db_config = load_yaml_config("config/database.yaml")
        conn = get_postgres_connection(db_config)
        conn.close()
        logger.info("PostgreSQL connectivity OK")
    except Exception as e:
        fail(f"PostgreSQL check failed: {e}")


# =========================================================
# Main
# =========================================================

def main():
    logger.info("Starting system health check")

    check_config()
    check_vector_store()
    check_embedding_model()

    # Uncomment if DB is mandatory for your deployment
    # check_postgres()

    logger.info("SYSTEM HEALTH CHECK: OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
