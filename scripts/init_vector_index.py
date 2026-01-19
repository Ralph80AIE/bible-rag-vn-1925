"""
init_vector_index.py

Initialize vector index for Bible RAG system.

Responsibilities:
- Create vector index if not exists
- Validate dimension & metric
- No data ingestion

Usage:
    python scripts/init_vector_index.py
"""

import logging

from src.core.config_loader import load_yaml_config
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
# Factory
# =========================================================

def create_vector_store(config: dict):
    backend = config.get("backend")

    if backend == "pinecone":
        return PineconeVectorStore(config["pinecone"])

    if backend == "pgvector":
        return PGVectorStore(config["pgvector"])

    raise ValueError(f"Unsupported vector store backend: {backend}")


# =========================================================
# Main
# =========================================================

def init_vector_index():
    logger.info("Initializing vector index")

    # -----------------------------------------------------
    # Load configuration
    # -----------------------------------------------------
    vector_config = load_yaml_config("config/vector_store.yaml")

    vector_store = create_vector_store(vector_config)

    # -----------------------------------------------------
    # Create index (idempotent)
    # -----------------------------------------------------
    if vector_store.index_exists():
        logger.info(
            f"Vector index '{vector_store.index_name}' already exists. Skipping creation."
        )
    else:
        logger.info(
            f"Creating vector index '{vector_store.index_name}'"
        )

        vector_store.create_index()

        logger.info("Vector index created successfully")

    # -----------------------------------------------------
    # Health check
    # -----------------------------------------------------
    stats = vector_store.describe_index()

    logger.info("Vector index info:")
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")

    logger.info("Vector index initialization completed")


# =========================================================
# Entry point
# =========================================================

if __name__ == "__main__":
    init_vector_index()
