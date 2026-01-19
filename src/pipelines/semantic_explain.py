# src/pipelines/semantic_explain.py

from typing import List, Dict
from collections import defaultdict

from src.core.logger import get_logger
from src.retrieval.semantic_search_v2 import RetrievedChunk


logger = get_logger(__name__)


class SemanticExplainer:
    """
    Explain why specific chunks were retrieved for a given query.
    Designed for:
    - Debugging
    - UI explainability
    - Portfolio-grade RAG transparency
    """

    def __init__(self, score_threshold: float = 0.5):
        self.score_threshold = score_threshold

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def explain(
        self,
        query: str,
        retrieved_chunks: List[RetrievedChunk],
        top_k: int = 5,
    ) -> Dict:
        """
        Build a structured explanation object.
        """

        logger.info(
            "Explaining semantic retrieval (query=%s, chunks=%d)",
            query,
            len(retrieved_chunks),
        )

        filtered = [
            c for c in retrieved_chunks if c.score >= self.score_threshold
        ]

        filtered = sorted(filtered, key=lambda c: c.score, reverse=True)[:top_k]

        explanation = {
            "query": query,
            "top_chunks": self._explain_chunks(filtered),
            "story_summary": self._build_story_summary(filtered),
        }

        return explanation

    # --------------------------------------------------
    # Internal
    # --------------------------------------------------

    def _explain_chunks(self, chunks: List[RetrievedChunk]) -> List[Dict]:
        """
        Explain each retrieved chunk individually.
        """

        explained = []

        for rank, chunk in enumerate(chunks, start=1):
            explained.append(
                {
                    "rank": rank,
                    "chunk_uid": chunk.chunk_uid,
                    "chunk_index": chunk.chunk_index,
                    "sentence_uid": chunk.sentence_uid,
                    "story_uid": chunk.story_uid,
                    "score": round(chunk.score, 4),
                    "chunk_text": chunk.chunk_text,
                    "why_relevant": self._build_why(chunk),
                }
            )

        return explained

    def _build_story_summary(self, chunks: List[RetrievedChunk]) -> List[Dict]:
        """
        Aggregate explainability at story level.
        """

        by_story = defaultdict(list)

        for chunk in chunks:
            by_story[chunk.story_uid].append(chunk)

        summaries = []

        for story_uid, story_chunks in by_story.items():
            scores = [c.score for c in story_chunks]

            summaries.append(
                {
                    "story_uid": story_uid,
                    "num_chunks": len(story_chunks),
                    "avg_score": round(sum(scores) / len(scores), 4),
                    "max_score": round(max(scores), 4),
                }
            )

        summaries.sort(key=lambda x: x["avg_score"], reverse=True)

        return summaries

    def _build_why(self, chunk: RetrievedChunk) -> str:
        """
        Human-readable explanation.
        This should be deterministic & safe (no LLM).
        """

        return (
            f"This chunk was retrieved because its semantic embedding "
            f"is highly similar to the query. "
            f"It belongs to sentence '{chunk.sentence_uid}' "
            f"within story '{chunk.story_uid}', "
            f"with a similarity score of {round(chunk.score, 3)}."
        )
