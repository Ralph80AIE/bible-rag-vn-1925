"""
streamlit_app.py

Interactive UI for Vietnamese Bible Semantic Search & RAG system.

Design principles:
- UI is a thin layer
- All intelligence lives in pipelines
- Configuration-driven
- Explicit and auditable
"""

import streamlit as st
from typing import Optional, Dict, Any

from src.core.logger import get_logger
from src.core.config_loader import load_yaml_config

from src.pipelines.rag_pipeline_v2 import run_rag_pipeline
from app.ui_utils import (
    render_retrieved_context,
    render_answer,
    render_metadata,
)

logger = get_logger(__name__)


# ============================================================
# App Configuration
# ============================================================

APP_TITLE = "Vietnamese Bible Semantic Search & RAG (1925)"
APP_DESCRIPTION = """
Semantic search & question answering over the Vietnamese Bible (1925 translation),
powered by sentence-level chunk embeddings and story-aware RAG.
"""


# ============================================================
# Sidebar Controls
# ============================================================

def render_sidebar() -> Dict[str, Any]:
    st.sidebar.header("Search Configuration")

    embedding_version = st.sidebar.selectbox(
        "Embedding Version",
        options=["e5-base-v1"],
        index=0,
        help="Embedding model version used for retrieval",
    )

    chunk_strategy = st.sidebar.selectbox(
        "Chunking Strategy",
        options=["semantic_v1"],
        index=0,
        help="How sentences were chunked before embedding",
    )

    top_k = st.sidebar.slider(
        "Top-K Retrieved Chunks",
        min_value=3,
        max_value=30,
        value=10,
        step=1,
    )

    return {
        "embedding_version": embedding_version,
        "chunk_strategy": chunk_strategy,
        "top_k": top_k,
    }


# ============================================================
# Main App
# ============================================================

def main():
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
    )

    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)

    # Load configs once
    rag_config = load_yaml_config("config/rag.yaml")

    sidebar_config = render_sidebar()

    # --------------------------------------------------------
    # User Input
    # --------------------------------------------------------

    question = st.text_input(
        "Enter your question",
        placeholder="Ví dụ: Đức tin là gì theo Kinh Thánh?",
    )

    submitted = st.button("Search")

    if not submitted or not question.strip():
        return

    # --------------------------------------------------------
    # Run RAG Pipeline
    # --------------------------------------------------------

    with st.spinner("Running semantic search & RAG..."):
        try:
            result = run_rag_pipeline(
                question=question,
                embedding_version=sidebar_config["embedding_version"],
                chunk_strategy=sidebar_config["chunk_strategy"],
                top_k=sidebar_config["top_k"],
                rag_config=rag_config,
            )
        except Exception as e:
            logger.exception("RAG pipeline failed")
            st.error(f"Pipeline error: {str(e)}")
            return

    # --------------------------------------------------------
    # Render Results
    # --------------------------------------------------------

    st.subheader("Answer")
    render_answer(result.answer)

    st.divider()

    st.subheader("Retrieved Context")
    render_retrieved_context(result.context_chunks)

    st.divider()

    st.subheader("Retrieval Metadata")
    render_metadata(result.metadata)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()
