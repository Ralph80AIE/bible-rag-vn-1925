# src/pipelines/incremental_index.py

from __future__ import annotations
from typing import List
from tqdm import tqdm

from src.core.logger import get_logger
from src.core.config_loader import load_config

from src.data.postgres_loader import PostgresLoader
from src.preprocessing.normalizer import TextNormalizer
from src.preprocessing.chunker import SentenceChunker
from src.preprocessing.metadata_builder_v2 import MetadataBuilderV2

from src.embedding.embedder import Embedder
from src.vector_store.base import VectorStore


logger = get_logger(__name__)


class IncrementalIndexPipeline:
    """
    Incremental indexing pipeline (v2).

    Index only sentences that:
    - have no embedding
    - OR belong to a new embedding_version
    - OR require re-chunking
    """

    def __init__(
        self,
        postgres: PostgresLoader,
        normalizer: TextNormalizer,
        chunker: SentenceChunker,
        metadata_builder: MetadataBuilderV2,
        embedder: Embedder,
        vector_store: VectorStore,
        batch_size: int = 64,
    ):
        self.postgres = postgres
        self.normalizer = normalizer
        self.chunker = chunker
        self.metadata_builder = metadata_builder
        self.embedder = embedder
        self.vector_store = vector_store
        self.batch_size = batch_size

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def run(self):
        logger.info("Starting incremental indexing pipeline (v2)")

        sentences = self._load_delta_sentences()

        if not sentences:
            logger.info("No new or updated sentences found. Index is up-to-date.")
            return

        logger.info("Loaded %d sentences for incremental indexing", len(sentences))

        all_chunks = []

        for sentence in tqdm(sentences, desc="Chunking sentences"):
            normalized = self.normalizer.normalize(sentence)
            chunks = self.chunker.chunk(normalized)
            all_chunks.extend(chunks)

        logger.info("Generated %d chunks for incremental indexing", len(all_chunks))

        self._index_chunks(all_chunks)

        logger.info("Incremental indexing completed successfully")

    # --------------------------------------------------
    # Internal
    # --------------------------------------------------

    def _load_delta_sentences(self) -> List[dict]:
        """
        Load sentences that need (re)indexing.
        """

        embedding_version = self.embedder.embedding_version
        chunk_strategy = self.chunker.strategy_name

        logger.info(
            "Checking for sentences missing embeddings "
            "(embedding_version=%s, chunk_strategy=%s)",
            embedding_version,
            chunk_strategy,
        )

        return self.postgres.fetch_sentences_missing_embeddings(
            embedding_version=embedding_version,
            chunk_strategy=chunk_strategy,
        )

    def _index_chunks(self, chunks: List[dict]):
        """
        Embed and upsert chunks in batches.
        """

        for i in tqdm(
            range(0, len(chunks), self.batch_size),
            desc="Embedding & upserting",
        ):
            batch = chunks[i : i + self.batch_size]

            texts = [c["chunk_text"] for c in batch]
            embeddings = self.embedder.embed_batch(texts)

            ids = []
            metadatas = []

            for chunk in batch:
                metadata = self.metadata_builder.build(chunk)
                ids.append(chunk["chunk_uid"])
                metadatas.append(metadata)

            self.vector_store.upsert(
                ids=ids,
                vectors=embeddings,
                metadatas=metadatas,
            )


# ======================================================
# Entrypoint
# ======================================================

def main():
    config = load_config()

    postgres = PostgresLoader.from_config(config.database)

    normalizer = TextNormalizer.from_config(config.preprocessing)
    chunker = SentenceChunker.from_config(config.preprocessing)
    metadata_builder = MetadataBuilderV2.from_config(config.embedding)

    embedder = Embedder.from_config(config.embedding)
    vector_store = VectorStore.from_config(config.vector_store)

    pipeline = IncrementalIndexPipeline(
        postgres=postgres,
        normalizer=normalizer,
        chunker=chunker,
        metadata_builder=metadata_builder,
        embedder=embedder,
        vector_store=vector_store,
        batch_size=config.embedding.batch_size,
    )

    pipeline.run()


if __name__ == "__main__":
    main()
