"""
Context Builder for RAG pipeline (v2).

Responsibilities:
- Structure retrieved chunks
- Preserve logical & canonical ordering
- Build grounded context for LLM prompting
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
from collections import defaultdict


# ============================================================
# Context Builder
# ============================================================

class ContextBuilder:
    """
    Build structured context from retrieved vector chunks.
    """

    def __init__(
        self,
        max_context_chunks: int = 8,
        include_metadata_header: bool = True,
    ) -> None:
        self.max_context_chunks = max_context_chunks
        self.include_metadata_header = include_metadata_header

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def build(
        self,
        results: Sequence[Any],
    ) -> Dict[str, Any]:
        """
        Build context bundle from vector search results.

        Args:
            results: List[VectorSearchResult]

        Returns:
            dict with keys:
            - context_text
            - sources
            - stats
        """
        if not results:
            return self._empty_context()

        # Step 1: truncate
        selected = list(results)[: self.max_context_chunks]

        # Step 2: normalize metadata
        chunks = [self._normalize_result(r) for r in selected]

        # Step 3: group by story
        grouped = self._group_by_story(chunks)

        # Step 4: order canonically
        ordered_chunks = self._canonical_order(grouped)

        # Step 5: build context text
        context_text = self._render_context_text(ordered_chunks)

        # Step 6: build sources
        sources = [self._build_source(c) for c in ordered_chunks]

        return {
            "context_text": context_text,
            "sources": sources,
            "stats": {
                "num_chunks": len(ordered_chunks),
                "num_stories": len(grouped),
            },
        }

    # --------------------------------------------------------
    # Normalization
    # --------------------------------------------------------

    def _normalize_result(self, result: Any) -> Dict[str, Any]:
        meta = result.metadata or {}

        return {
            "chunk_uid": result.id,
            "score": result.score,
            "chunk_text": meta.get("chunk_text", "").strip(),
            "story_uid": meta.get("story_uid"),
            "book": meta.get("book"),
            "chapter": meta.get("chapter"),
            "sentence_index_start": meta.get("sentence_index_start"),
            "sentence_index_end": meta.get("sentence_index_end"),
            "sentence_uids": meta.get("sentence_uids", []),
            "testament": meta.get("testament"),
        }

    # --------------------------------------------------------
    # Grouping & Ordering
    # --------------------------------------------------------

    def _group_by_story(
        self,
        chunks: Sequence[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for chunk in chunks:
            grouped[chunk["story_uid"]].append(chunk)

        return grouped

    def _canonical_order(
        self,
        grouped: Dict[str, List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """
        Canonical ordering:
        book → chapter → sentence_index_start
        """
        ordered: List[Dict[str, Any]] = []

        for story_uid in sorted(grouped.keys()):
            chunks = grouped[story_uid]
            chunks.sort(
                key=lambda c: (
                    c["book"] or "",
                    c["chapter"] or 0,
                    c["sentence_index_start"] or 0,
                )
            )
            ordered.extend(chunks)

        return ordered

    # --------------------------------------------------------
    # Rendering
    # --------------------------------------------------------

    def _render_context_text(
        self,
        chunks: Sequence[Dict[str, Any]],
    ) -> str:
        blocks: List[str] = []

        for idx, chunk in enumerate(chunks, start=1):
            header = ""
            if self.include_metadata_header:
                header = self._render_header(chunk, idx)

            text = chunk["chunk_text"]

            if header:
                blocks.append(f"{header}\n{text}")
            else:
                blocks.append(text)

        return "\n\n".join(blocks).strip()

    def _render_header(self, chunk: Dict[str, Any], idx: int) -> str:
        ref = f"{chunk['book']} {chunk['chapter']}"
        sent_range = (
            f"{chunk['sentence_index_start']}"
            if chunk["sentence_index_start"] == chunk["sentence_index_end"]
            else f"{chunk['sentence_index_start']}-{chunk['sentence_index_end']}"
        )

        return f"[{idx}] {ref} (sentences {sent_range})"

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    def _build_source(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "chunk_uid": chunk["chunk_uid"],
            "story_uid": chunk["story_uid"],
            "book": chunk["book"],
            "chapter": chunk["chapter"],
            "sentence_index_start": chunk["sentence_index_start"],
            "sentence_index_end": chunk["sentence_index_end"],
            "score": chunk["score"],
        }

    # --------------------------------------------------------
    # Empty
    # --------------------------------------------------------

    def _empty_context(self) -> Dict[str, Any]:
        return {
            "context_text": "",
            "sources": [],
            "stats": {
                "num_chunks": 0,
                "num_stories": 0,
            },
        }
