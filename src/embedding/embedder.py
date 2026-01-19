# src/embedding/embedder.py

from typing import List, Optional
import logging

from src.embedding.embedding_version import EmbeddingVersion


logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Unified embedding interface for chunk-based semantic indexing.

    Supports:
    - SentenceTransformer models
    - OpenAI-compatible embedding APIs

    Embedding unit:
        chunk_text (string)
    """

    def __init__(
        self,
        model_name: str,
        backend: str = "sentence_transformer",
        batch_size: int = 32,
        device: Optional[str] = None,
        normalize: bool = True,
        api_key: Optional[str] = None,
    ):
        self.model_name = model_name
        self.backend = backend
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self.api_key = api_key

        self._model = None
        self._embedding_dim = None

        self.embedding_version = EmbeddingVersion.from_config(
            model_name=model_name,
            backend=backend,
        )

        self._load_model()

    # -----------------------------------------------------
    # Public API
    # -----------------------------------------------------

    @property
    def embedding_dim(self) -> int:
        if self._embedding_dim is None:
            raise RuntimeError("Embedding dimension not initialized")
        return self._embedding_dim

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a batch of chunk texts.
        Returns:
            List of embedding vectors (list[float])
        """

        if not texts:
            return []

        logger.info(
            "Embedding %d chunks using %s (%s)",
            len(texts),
            self.model_name,
            self.backend,
        )

        if self.backend == "sentence_transformer":
            return self._embed_sentence_transformer(texts)

        if self.backend == "openai":
            return self._embed_openai(texts)

        raise ValueError(f"Unsupported embedding backend: {self.backend}")

    # -----------------------------------------------------
    # Internal loaders
    # -----------------------------------------------------

    def _load_model(self):
        if self.backend == "sentence_transformer":
            self._load_sentence_transformer()
        elif self.backend == "openai":
            self._load_openai()
        else:
            raise ValueError(f"Unsupported embedding backend: {self.backend}")

    def _load_sentence_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed"
            ) from e

        logger.info("Loading SentenceTransformer model: %s", self.model_name)

        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        self._embedding_dim = self._model.get_sentence_embedding_dimension()

    def _load_openai(self):
        try:
            import openai
        except ImportError as e:
            raise ImportError("openai package is not installed") from e

        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        openai.api_key = self.api_key
        self._model = openai

        # OpenAI models expose fixed dimensions
        self._embedding_dim = self._infer_openai_dim(self.model_name)

    # -----------------------------------------------------
    # Backend implementations
    # -----------------------------------------------------

    def _embed_sentence_transformer(self, texts: List[str]) -> List[List[float]]:
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        """
        OpenAI embedding API supports batching internally.
        """
        response = self._model.embeddings.create(
            model=self.model_name,
            input=texts,
        )

        return [item.embedding for item in response.data]

    # -----------------------------------------------------
    # Utilities
    # -----------------------------------------------------

    @staticmethod
    def _infer_openai_dim(model_name: str) -> int:
        """
        Hardcoded mapping for OpenAI embedding dimensions.
        """
        if "3-small" in model_name:
            return 1536
        if "3-large" in model_name:
            return 3072
        raise ValueError(f"Unknown OpenAI embedding model: {model_name}")
