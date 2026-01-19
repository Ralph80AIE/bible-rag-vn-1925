"""
reranker.py

Sentence-level semantic reranker (v2).

Design:
- input  : query + sentence candidates
- output : re-ranked sentences with rerank score
- usage  : after vector search aggregation

Reranker ≠ Retriever
Reranker = precision layer
"""

from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Data structures
# -------------------------------------------------------------------

class RerankResult:
    """
    Reranked sentence result.
    """

    def __init__(
        self,
        sentence_uid: str,
        story_uid: str,
        score: float,
        metadata: Dict[str, Any],
    ):
        self.sentence_uid = sentence_uid
        self.story_uid = story_uid
        self.score = score
        self.metadata = metadata


# -------------------------------------------------------------------
# Base Reranker
# -------------------------------------------------------------------

class BaseReranker:
    """
    Interface for all rerankers.
    """

    def rerank(
        self,
        query: str,
        sentences: List[Dict[str, Any]],
        top_k: int,
    ) -> List[RerankResult]:
        raise NotImplementedError


# -------------------------------------------------------------------
# Cross-Encoder Reranker (Sentence-level)
# -------------------------------------------------------------------

class CrossEncoderReranker(BaseReranker):
    """
    Cross-encoder based reranker.

    Expected sentence input structure:
    {
        "sentence_uid": str,
        "story_uid": str,
        "sentence_text": str,
        "vector_score": float
    }
    """

    def __init__(
        self,
        model_name: str,
        batch_size: int = 16,
        normalize_score: bool = True,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_score = normalize_score

        self._load_model()

    # ---------------------------------------------------------------
    # Model loading
    # ---------------------------------------------------------------

    def _load_model(self):
        """
        Lazy-load cross encoder.
        """

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers is required for CrossEncoderReranker"
            ) from e

        logger.info(f"Loading CrossEncoder model: {self.model_name}")
        self.model = CrossEncoder(self.model_name)

    # ---------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------

    def rerank(
        self,
        query: str,
        sentences: List[Dict[str, Any]],
        top_k: int,
    ) -> List[RerankResult]:
        """
        Rerank sentences using cross-encoder.
        """

        if not sentences:
            return []

        logger.info(f"Reranking {len(sentences)} sentences")

        pairs = [
            (query, s["sentence_text"])
            for s in sentences
        ]

        scores = self._predict(pairs)

        reranked = []
        for s, score in zip(sentences, scores):
            reranked.append(
                RerankResult(
                    sentence_uid=s["sentence_uid"],
                    story_uid=s["story_uid"],
                    score=score,
                    metadata={
                        "vector_score": s.get("vector_score"),
                        "reranker_model": self.model_name,
                    },
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)

        return reranked[:top_k]

    # ---------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------

    def _predict(self, pairs: List[tuple]) -> List[float]:
        """
        Batched inference.
        """

        scores: List[float] = []

        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            batch_scores = self.model.predict(batch)
            scores.extend(batch_scores.tolist())

        if self.normalize_score:
            scores = self._normalize(scores)

        return scores

    def _normalize(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to [0,1] for stability.
        """

        if not scores:
            return scores

        min_s = min(scores)
        max_s = max(scores)

        if max_s == min_s:
            return [0.5 for _ in scores]

        return [(s - min_s) / (max_s - min_s) for s in scores]


# -------------------------------------------------------------------
# Lightweight Heuristic Reranker (optional)
# -------------------------------------------------------------------

class HeuristicReranker(BaseReranker):
    """
    Simple reranker using vector score only.
    Useful for debugging / fallback.
    """

    def rerank(
        self,
        query: str,
        sentences: List[Dict[str, Any]],
        top_k: int,
    ) -> List[RerankResult]:

        ranked = sorted(
            sentences,
            key=lambda s: s.get("vector_score", float("inf"))
        )

        results = []
        for s in ranked[:top_k]:
            results.append(
                RerankResult(
                    sentence_uid=s["sentence_uid"],
                    story_uid=s["story_uid"],
                    score=1.0 - s.get("vector_score", 0.0),
                    metadata={"method": "heuristic"},
                )
            )

        return results
