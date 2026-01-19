"""
build_index.py

End-to-end indexing pipeline for Vietnamese Bible (1925 translation)

Logical unit  : story
Embedding unit: sentence

Pipeline:
PostgreSQL
  -> sentence + text_normalization
  -> embedding generation
  -> vector database (Pinecone / pgvector)
  -> embedding metadata tracking (PostgreSQL)
"""

from typing import List, Dict, Any
from dataclasses import dataclass
from datetime import datetime
import logging

from src.core.config_loader import load_yaml_config
from src.data.postgres import (
    get_postgres_connection,
    fetch_sentences_for_indexing,
    insert_embedding_metadata,
)
from src.embedding.embedder import EmbeddingModel
from src.vector_store.base import VectorStore
from src.vector_store.pinecone_store import PineconeVectorStore


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

PIPELINE_VERSION = "v1.0"
EMBEDDING_SCOPE = "sentence"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Data structure
# -------------------------------------------------------------------

@dataclass
class SentenceRecord:
    sentence_uid: str
    story_uid: str
    sentence_index: int
    text_clean: str
    book_name_en: str
    book_group_name_en: str
    chapter_no: int
    story_order: int
    language_code: str
    translation_code: str


# -------------------------------------------------------------------
# Vector store factory
# -------------------------------------------------------------------

def create_vector_store(config: dict) -> VectorStore:
    backend = config["backend"]

    if backend == "pinecone":
        return PineconeVectorStore(config["pinecone"])

    raise ValueError(f"Unsupported vector store backend: {backend}")


# -------------------------------------------------------------------
# Metadata builder
# -------------------------------------------------------------------

def build_metadata(
    record: SentenceRecord,
    embedding_model: str
) -> Dict[str, Any]:
    """
    Metadata attached to each vector.
    Designed for:
    - filtering
    - citation
    - explainability
    """

    return {
        "sentence_uid": record.sentence_uid,
        "story_uid": record.story_uid,
        "sentence_index": record.sentence_index,
        "book": record.book_name_en,
        "book_group": record.book_group_name_en,
        "chapter": record.chapter_no,
        "story_order": record.story_order,
        "language": record.language_code,
        "translation": record.translation_code,
        "embedding_scope": EMBEDDING_SCOPE,
        "embedding_model": embedding_model,
        "pipeline_version": PIPELINE_VERSION,
    }


# -------------------------------------------------------------------
# Main indexing pipeline
# -------------------------------------------------------------------

def build_index():
    logger.info("Starting build_index pipeline")

    # 1. Load configurations
    db_config = load_yaml_config("config/database.yaml")
    embedding_config = load_yaml_config("config/embedding.yaml")
    vector_config = load_yaml_config("config/vector_store.yaml")

    # 2. Initialize components
    embedder = EmbeddingModel(
        model_name=embedding_config["model_name"],
        batch_size=embedding_config.get("batch_size", 32),
    )

    vector_store = create_vector_store(vector_config)

    # 3. Connect PostgreSQL
    pg_conn = get_postgres_connection(db_config)

    # 4. Fetch sentences to index
    records: List[SentenceRecord] = fetch_sentences_for_indexing(
        pg_conn,
        language_code=embedding_config.get("language", "vi"),
        translation_code=embedding_config.get("translation", "1925"),
    )

    logger.info(f"Fetched {len(records)} sentences from PostgreSQL")

    if not records:
        logger.warning("No records found. Exiting.")
        return

    # 5. Prepare batches
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    vector_ids: List[str] = []

    for record in records:
        texts.append(record.text_clean)
        metadatas.append(
            build_metadata(record, embedder.model_name)
        )
        vector_ids.append(record.sentence_uid)

    # 6. Generate embeddings (batched internally)
    logger.info("Generating embeddings")
    embeddings = embedder.embed(texts)

    assert len(embeddings) == len(vector_ids)

    # 7. Upsert into vector store
    logger.info("Upserting vectors into vector store")
    vector_store.upsert(
        ids=vector_ids,
        vectors=embeddings,
        metadatas=metadatas,
    )

    # 8. Track embedding metadata in PostgreSQL
    logger.info("Recording embedding metadata in PostgreSQL")

    now = datetime.utcnow()

    embedding_rows = []
    for record in records:
        embedding_rows.append({
            "embedding_scope": EMBEDDING_SCOPE,
            "ref_uid": record.sentence_uid,
            "embedding_model": embedder.model_name,
            "pipeline_version": PIPELINE_VERSION,
            "vector_index_name": vector_store.index_name,
            "vector_dim": embedder.embedding_dim,
            "created_at": now,
        })

    insert_embedding_metadata(pg_conn, embedding_rows)

    logger.info(
        f"Indexing completed successfully. Total vectors indexed: {len(vector_ids)}"
    )


# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------

if __name__ == "__main__":
    build_index()
