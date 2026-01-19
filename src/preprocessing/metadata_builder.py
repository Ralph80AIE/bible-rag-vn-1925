# src/preprocessing/metadata_builder.py

from typing import Dict, Any


class MetadataBuilder:
    """
    Build metadata for vector storage and RAG retrieval.

    Metadata design principles:
    - sentence_uid is the primary key
    - story_uid is the logical grouping unit
    - no verse awareness
    - metadata must be serializable
    """

    def __init__(
        self,
        embedding_model: str,
        pipeline_version: str,
        vector_index_name: str,
    ):
        self.embedding_model = embedding_model
        self.pipeline_version = pipeline_version
        self.vector_index_name = vector_index_name

    # ==================================================
    # Public API
    # ==================================================

    def build_vector_payload(
        self,
        chunk: Dict[str, Any],
        extra_metadata: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Build a full vector payload.

        Input chunk contract:
        {
            chunk_text,
            chunk_index,
            sentence_uid,
            story_uid,
            chunk_strategy
        }

        Output payload:
        {
            id,
            text,
            metadata
        }
        """

        vector_id = self._build_vector_id(
            chunk["sentence_uid"],
            chunk["chunk_index"],
        )

        metadata = self._build_metadata(chunk)

        if extra_metadata:
            metadata.update(extra_metadata)

        return {
            "id": vector_id,
            "text": chunk["chunk_text"],
            "metadata": metadata,
        }

    # ==================================================
    # Internal builders
    # ==================================================

    def _build_vector_id(self, sentence_uid: str, chunk_index: int) -> str:
        """
        Deterministic vector ID.
        """
        return f"{sentence_uid}__chunk_{chunk_index}"

    def _build_metadata(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Core metadata attached to each vector.
        """
        return {
            "sentence_uid": chunk["sentence_uid"],
            "story_uid": chunk["story_uid"],
            "chunk_index": chunk["chunk_index"],
            "chunk_strategy": chunk["chunk_strategy"],
            "embedding_model": self.embedding_model,
            "pipeline_version": self.pipeline_version,
            "vector_index_name": self.vector_index_name,
        }
