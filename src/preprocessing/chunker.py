# src/preprocessing/chunker.py

from __future__ import annotations
from typing import List, Dict, Optional
from dataclasses import dataclass
import hashlib


# =========================
# Data Model
# =========================

@dataclass
class Chunk:
    chunk_id: str
    chunk_text: str
    sentence_uids: List[str]
    story_uid: str
    book_id: str
    chapter_no: int
    story_order: int
    verse_start: Optional[int]
    verse_end: Optional[int]
    chunk_type: str


# =========================
# Chunker Core
# =========================

class ChunkerV2:
    """
    Semantic-aware Chunker (v2)

    Strategy:
    - Primary: group by story_uid
    - Secondary: sentence windowing if story too long
    """

    def __init__(
        self,
        max_tokens: int = 300,
        sentence_window: int = 5,
    ):
        self.max_tokens = max_tokens
        self.sentence_window = sentence_window

    # -------------------------
    # Public API
    # -------------------------

    def chunk(self, sentences: List[Dict]) -> List[Chunk]:
        """
        Input: sentences sorted by sentence_index
        Output: list[Chunk]
        """

        grouped = self._group_by_story(sentences)

        chunks: List[Chunk] = []

        for story_uid, story_sentences in grouped.items():
            story_chunks = self._chunk_story(story_sentences)
            chunks.extend(story_chunks)

        return chunks

    # -------------------------
    # Story Chunking
    # -------------------------

    def _chunk_story(self, sentences: List[Dict]) -> List[Chunk]:
        """
        If story fits in max_tokens → 1 chunk
        Else → sliding window by sentences
        """

        total_tokens = sum(len(s["tokens"].split()) for s in sentences)

        if total_tokens <= self.max_tokens:
            return [self._build_story_chunk(sentences)]

        return self._sentence_window_chunks(sentences)

    # -------------------------
    # Chunk Builders
    # -------------------------

    def _build_story_chunk(self, sentences: List[Dict]) -> Chunk:
        text = " ".join(s["text_clean"] for s in sentences)
        sentence_uids = [s["sentence_uid"] for s in sentences]

        meta = sentences[0]

        return Chunk(
            chunk_id=self._make_chunk_id(sentence_uids),
            chunk_text=text,
            sentence_uids=sentence_uids,
            story_uid=meta["story_uid"],
            book_id=meta["book_id"],
            chapter_no=meta["chapter_no"],
            story_order=meta["story_order"],
            verse_start=meta.get("verse_start"),
            verse_end=meta.get("verse_end"),
            chunk_type="story",
        )

    def _sentence_window_chunks(self, sentences: List[Dict]) -> List[Chunk]:
        chunks: List[Chunk] = []

        for i in range(0, len(sentences), self.sentence_window):
            window = sentences[i : i + self.sentence_window]

            if not window:
                continue

            text = " ".join(s["text_clean"] for s in window)
            sentence_uids = [s["sentence_uid"] for s in window]
            meta = window[0]

            chunks.append(
                Chunk(
                    chunk_id=self._make_chunk_id(sentence_uids),
                    chunk_text=text,
                    sentence_uids=sentence_uids,
                    story_uid=meta["story_uid"],
                    book_id=meta["book_id"],
                    chapter_no=meta["chapter_no"],
                    story_order=meta["story_order"],
                    verse_start=window[0].get("verse_start"),
                    verse_end=window[-1].get("verse_end"),
                    chunk_type="sentence_window",
                )
            )

        return chunks

    # -------------------------
    # Helpers
    # -------------------------

    def _group_by_story(self, sentences: List[Dict]) -> Dict[str, List[Dict]]:
        grouped: Dict[str, List[Dict]] = {}
        for s in sentences:
            grouped.setdefault(s["story_uid"], []).append(s)
        return grouped

    def _make_chunk_id(self, sentence_uids: List[str]) -> str:
        raw = "|".join(sentence_uids)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()
