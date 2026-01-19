# src/preprocessing/metadata_builder_v2.py

from __future__ import annotations
from typing import Dict, Any
from dataclasses import asdict

from src.preprocessing.chunker import Chunk


# =========================
# Metadata Builder v2
# =========================

class MetadataBuilderV2:
    """
    Build vector-store-ready metadata from Chunk objects.

    Responsibilities:
    - Normalize metadata schema
    - Attach embedding & pipeline version
    - Ensure JSON-serializable output
    """

    def __init__(
        self,
        embedding_version: str,
        pipeline_version: str = "rag_v2",
    ):
        self.embedding_version = embedding_version
        self.pipeline_version = pipeline_version

    # -------------------------
    # Public API
    # -------------------------

    def build(self, chunk: Chunk) -> Dict[str, Any]:
        """
        Convert Chunk → vector metadata dict
        """

        return {
            "chunk_id": chunk.chunk_id,
            "story_uid": chunk.story_uid,
            "sentence_uids": chunk.sentence_uids,
            "book_id": chunk.book_id,
            "chapter_no": chunk.chapter_no,
            "story_order": chunk.story_order,
            "chunk_type": chunk.chunk_type,
            "verse_start": chunk.verse_start,
            "verse_end": chunk.verse_end,
            "embedding_version": self.embedding_version,
            "pipeline_version": self.pipeline_version,
        }

    # -------------------------
    # Batch API
    # -------------------------

    def build_batch(self, chunks: list[Chunk]) -> list[Dict[str, Any]]:
        return [self.build(chunk) for chunk in chunks]
