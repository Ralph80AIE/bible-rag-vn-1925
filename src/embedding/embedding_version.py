"""
Embedding Version Specification (v2)

Defines a stable, explicit contract for embedding pipelines.

An embedding_version captures:
- model identity
- chunking strategy
- normalization pipeline
- dimensionality
- compatibility constraints
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any


# ============================================================
# EmbeddingVersion
# ============================================================

@dataclass(frozen=True)
class EmbeddingVersion:
    """
    Immutable embedding version descriptor.
    """

    name: str
    model_name: str
    dimension: int
    chunk_strategy: str
    normalization_pipeline: str
    description: str = ""

    # --------------------------------------------------------
    # Serialization
    # --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embedding_version": self.name,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "chunk_strategy": self.chunk_strategy,
            "normalization_pipeline": self.normalization_pipeline,
            "description": self.description,
        }

    # --------------------------------------------------------
    # Compatibility
    # --------------------------------------------------------

    def is_compatible_with(self, other: "EmbeddingVersion") -> bool:
        """
        Check if two embedding versions can share the same vector index.
        """
        return (
            self.dimension == other.dimension
            and self.model_name == other.model_name
            and self.chunk_strategy == other.chunk_strategy
            and self.normalization_pipeline == other.normalization_pipeline
        )


# ============================================================
# Registry
# ============================================================

class EmbeddingVersionRegistry:
    """
    Central registry for all supported embedding versions.
    """

    _versions: Dict[str, EmbeddingVersion] = {}

    # --------------------------------------------------------

    @classmethod
    def register(cls, version: EmbeddingVersion) -> None:
        if version.name in cls._versions:
            raise ValueError(
                f"EmbeddingVersion '{version.name}' already registered."
            )
        cls._versions[version.name] = version

    @classmethod
    def get(cls, name: str) -> EmbeddingVersion:
        if name not in cls._versions:
            raise KeyError(
                f"EmbeddingVersion '{name}' is not registered."
            )
        return cls._versions[name]

    @classmethod
    def list_all(cls) -> Dict[str, EmbeddingVersion]:
        return dict(cls._versions)


# ============================================================
# Default Versions
# ============================================================

# --- Sentence / Chunk semantic embedding --------------------

E5_BASE_V1 = EmbeddingVersion(
    name="e5-base-v1",
    model_name="intfloat/multilingual-e5-base",
    dimension=768,
    chunk_strategy="semantic_v1",
    normalization_pipeline="nlp_v1",
    description="Multilingual E5-base, chunk-level semantic embedding",
)

# --- Lightweight / fast embedding ---------------------------

E5_SMALL_V1 = EmbeddingVersion(
    name="e5-small-v1",
    model_name="intfloat/multilingual-e5-small",
    dimension=384,
    chunk_strategy="semantic_v1",
    normalization_pipeline="nlp_v1",
    description="Lightweight E5-small, faster indexing",
)

# --- OpenAI example ------------------------------------------

OPENAI_TEXT_3_SMALL = EmbeddingVersion(
    name="openai-text-3-small-v1",
    model_name="text-embedding-3-small",
    dimension=1536,
    chunk_strategy="semantic_v1",
    normalization_pipeline="nlp_v1",
    description="OpenAI embedding v3 (small)",
)


# ============================================================
# Auto-register defaults
# ============================================================

EmbeddingVersionRegistry.register(E5_BASE_V1)
EmbeddingVersionRegistry.register(E5_SMALL_V1)
EmbeddingVersionRegistry.register(OPENAI_TEXT_3_SMALL)
