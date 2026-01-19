"""
ui_utils.py

Reusable Streamlit UI helpers for rendering
RAG answers, retrieved context, and metadata.

Design principles:
- Presentation only
- No business logic
- Schema-aware, defensive rendering
"""

import streamlit as st
from typing import List, Dict, Any


# ============================================================
# Answer Rendering
# ============================================================

def render_answer(answer: str) -> None:
    """
    Render the final generated answer.
    """
    if not answer:
        st.warning("No answer generated.")
        return

    st.markdown(
        f"""
        <div style="
            background-color:#f6f9fc;
            padding:16px;
            border-radius:8px;
            font-size:1.05rem;
            line-height:1.6;
        ">
        {answer}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Retrieved Context Rendering
# ============================================================

def render_retrieved_context(context_chunks: List[Dict[str, Any]]) -> None:
    """
    Render retrieved context chunks with metadata.

    Expected chunk schema:
    {
        "chunk_uid": str,
        "text": str,
        "score": float,
        "metadata": {
            "book_name_vi": str,
            "chapter_no": int,
            "story_order": int,
            "sentence_indices": List[int],
            ...
        }
    }
    """

    if not context_chunks:
        st.info("No context retrieved.")
        return

    for idx, chunk in enumerate(context_chunks, start=1):
        score = chunk.get("score")
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})

        with st.expander(f"Chunk #{idx} | Score: {score:.4f}" if score else f"Chunk #{idx}"):

            st.markdown(text)

            _render_chunk_metadata(metadata)


def _render_chunk_metadata(metadata: Dict[str, Any]) -> None:
    """
    Render metadata for a single chunk.
    """
    if not metadata:
        return

    cols = st.columns(3)

    with cols[0]:
        _render_if_exists("Book", metadata.get("book_name_vi"))
        _render_if_exists("Book (EN)", metadata.get("book_name_en"))

    with cols[1]:
        _render_if_exists("Chapter", metadata.get("chapter_no"))
        _render_if_exists("Story Order", metadata.get("story_order"))

    with cols[2]:
        _render_if_exists("Story UID", metadata.get("story_uid"))
        _render_if_exists("Chunk UID", metadata.get("chunk_uid"))

    sentence_indices = metadata.get("sentence_indices")
    if sentence_indices:
        st.caption(f"Sentences: {', '.join(map(str, sentence_indices))}")


# ============================================================
# Metadata Rendering (Debug / Explainability)
# ============================================================

def render_metadata(metadata: Dict[str, Any]) -> None:
    """
    Render retrieval & pipeline metadata.

    Expected metadata schema:
    {
        "embedding_version": str,
        "chunk_strategy": str,
        "top_k": int,
        "retrieved_chunks": int,
        "vector_store": str,
        "latency_ms": float,
        ...
    }
    """

    if not metadata:
        st.info("No metadata available.")
        return

    with st.expander("Pipeline Metadata"):
        for key, value in metadata.items():
            st.write(f"**{key}**: {value}")


# ============================================================
# Helpers
# ============================================================

def _render_if_exists(label: str, value: Any) -> None:
    """
    Render a labeled value if it exists.
    """
    if value is None:
        return
    st.write(f"**{label}:** {value}")
