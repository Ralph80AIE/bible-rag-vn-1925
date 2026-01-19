# src/preprocessing/normalizer.py

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import re
import unicodedata

# =========================
# Config
# =========================

DEFAULT_PIPELINE_VERSION = "nlp_v2"


# =========================
# Data Model
# =========================

@dataclass
class NormalizedText:
    sentence_uid: str
    text_clean: str
    text_lower: str
    tokens: List[str]
    lemmas: List[str]
    pipeline_version: str = DEFAULT_PIPELINE_VERSION


# =========================
# Normalizer Core
# =========================

class TextNormalizer:
    """
    Text Normalization Pipeline (v2)

    Responsibilities:
    - Unicode normalization
    - Cleaning punctuation / noise
    - Lowercasing
    - Tokenization
    - Lemmatization (lightweight, rule-based)
    """

    def __init__(
        self,
        language_code: str = "vi",
        pipeline_version: str = DEFAULT_PIPELINE_VERSION,
        keep_punctuation: bool = False,
    ):
        self.language_code = language_code
        self.pipeline_version = pipeline_version
        self.keep_punctuation = keep_punctuation

    # -------------------------
    # Public API
    # -------------------------

    def normalize(self, sentence_row: Dict) -> NormalizedText:
        """
        Input:
            sentence_row = {
                "sentence_uid": "...",
                "text_raw" | "text_nfc" | "text_clean": "..."
            }
        """

        sentence_uid = sentence_row["sentence_uid"]
        raw_text = self._select_text(sentence_row)

        text_nfc = self._unicode_normalize(raw_text)
        text_clean = self._clean_text(text_nfc)
        text_lower = text_clean.lower()

        tokens = self._tokenize(text_lower)
        lemmas = self._lemmatize(tokens)

        return NormalizedText(
            sentence_uid=sentence_uid,
            text_clean=text_clean,
            text_lower=text_lower,
            tokens=tokens,
            lemmas=lemmas,
            pipeline_version=self.pipeline_version,
        )

    # -------------------------
    # Internal Steps
    # -------------------------

    def _select_text(self, row: Dict) -> str:
        """
        Priority:
        1. text_clean
        2. text_nfc
        3. text_raw
        """
        return (
            row.get("text_clean")
            or row.get("text_nfc")
            or row.get("text_raw")
            or ""
        )

    def _unicode_normalize(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)

    def _clean_text(self, text: str) -> str:
        """
        Remove unwanted characters while preserving
        diacritics (important for Vietnamese)
        """
        text = text.strip()

        if not self.keep_punctuation:
            text = re.sub(r"[^\w\sÀ-ỹ]", " ", text)

        text = re.sub(r"\s+", " ", text)
        return text

    def _tokenize(self, text: str) -> List[str]:
        """
        Lightweight tokenizer.
        For VI: whitespace-based (upgradeable later)
        """
        if not text:
            return []
        return text.split(" ")

    def _lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Placeholder for future NLP upgrade.
        Currently identity mapping.
        """
        if self.language_code == "vi":
            return tokens
        return tokens


# =========================
# Batch Utilities
# =========================

def normalize_batch(
    rows: List[Dict],
    language_code: str = "vi",
    pipeline_version: str = DEFAULT_PIPELINE_VERSION,
) -> List[Dict]:
    """
    Normalize a batch of sentence rows
    Return dicts ready for DB insert
    """
    normalizer = TextNormalizer(
        language_code=language_code,
        pipeline_version=pipeline_version,
    )

    results = []
    for row in rows:
        norm = normalizer.normalize(row)
        results.append(
            {
                "sentence_uid": norm.sentence_uid,
                "text_clean": norm.text_clean,
                "text_lower": norm.text_lower,
                "tokens": " ".join(norm.tokens),
                "lemmas": " ".join(norm.lemmas),
                "pipeline_version": norm.pipeline_version,
            }
        )

    return results
