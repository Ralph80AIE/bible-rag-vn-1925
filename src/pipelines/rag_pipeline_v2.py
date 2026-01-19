"""
rag_pipeline_v2.py

End-to-end RAG pipeline for Vietnamese Bible (1925)

Responsibilities:
- Embed query
- Retrieve relevant chunks
- Optional reranking
- Context construction
- Answer generation
- Optional semantic explanation
"""

from typing import Dict, Any, Optional, List

from src.core.logger import get_logger
from src.core.config_loader import load_yaml_config

from src.rag.prompt_manager import PromptManager
from src.rag.context_builder import ContextBuilder
from src.rag.answer_generator import AnswerGenerator

from src.retrieval.semantic_search_v2 import SemanticSearchV2
from src.retrieval.reranker import Reranker
from src.embedding.embedder import EmbeddingModel


logger = get_logger(__name__)


class RAGPipelineV2:
    """
    Orchestrates the full RAG workflow (v2).
    """

    def __init__(
        self,
        llm,
        vector_store,
        embedder: EmbeddingModel,
        config_path: str = "config/rag.yaml",
        prompt_template_path: str = "prompts/prompt_templates.yaml",
        prompt_version_path: str = "prompts/prompt_versions.yaml",
    ):
        self.config = load_yaml_config(config_path)

        # -----------------------------------------------------
        # Prompt system
        # -----------------------------------------------------

        self.prompt_manager = PromptManager(
            prompt_file=prompt_template_path
        )

        self.prompt_versions = load_yaml_config(
            prompt_version_path
        )

        # -----------------------------------------------------
        # Core components
        # -----------------------------------------------------

        self.embedder = embedder

        self.semantic_search = SemanticSearchV2(
            vector_store=vector_store,
            top_k=self.config.get("top_k", 10),
        )

        self.reranker: Optional[Reranker] = None
        if self.config.get("enable_reranker", False):
            self.reranker = Reranker(
                model_name=self.config.get(
                    "reranker_model",
                    "cross-encoder/ms-marco-MiniLM-L-6-v2",
                ),
                top_n=self.config.get("rerank_top_n", 5),
            )

        self.context_builder = ContextBuilder(
            max_tokens=self.config.get(
                "max_context_tokens", 1500
            )
        )

        self.answer_generator = AnswerGenerator(
            llm=llm,
            prompt_manager=self.prompt_manager,
            context_builder=self.context_builder,
            answer_prompt_key=self._active_prompt(
                "rag_answer"
            ),
            fallback_prompt_key=self._active_prompt(
                "insufficient_context"
            ),
        )

        self.enable_semantic_explain = self.config.get(
            "enable_semantic_explain", False
        )

    # =====================================================
    # Public API
    # =====================================================

    def run(
        self,
        question: str,
        filter: Optional[Dict[str, Any]] = None,
        explain: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute full RAG pipeline.
        """

        logger.info("RAG pipeline started")

        # -------------------------------------------------
        # 1. Embed query
        # -------------------------------------------------

        query_vector = self.embedder.embed_query(question)

        # -------------------------------------------------
        # 2. Semantic retrieval
        # -------------------------------------------------

        retrieved_chunks = self.semantic_search.search(
            query_vector=query_vector,
            filter=filter,
        )

        logger.info(
            "Retrieved %d chunks", len(retrieved_chunks)
        )

        # -------------------------------------------------
        # 3. Optional reranking
        # -------------------------------------------------

        if self.reranker and retrieved_chunks:
            retrieved_chunks = self.reranker.rerank(
                query=question,
                results=retrieved_chunks,
            )

            logger.info(
                "Reranked to %d chunks",
                len(retrieved_chunks),
            )

        # -------------------------------------------------
        # 4. Answer generation
        # -------------------------------------------------

        answer_payload = self.answer_generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        result: Dict[str, Any] = {
            "pipeline_version": "rag_v2",
            "question": question,
            "answer": answer_payload["answer"],
            "used_context": answer_payload[
                "used_context"
            ],
            "context_size": answer_payload[
                "context_size"
            ],
            "retrieved_chunks": retrieved_chunks,
        }

        # -------------------------------------------------
        # 5. Optional semantic explanation
        # -------------------------------------------------

        if explain or self.enable_semantic_explain:
            result[
                "semantic_explanation"
            ] = self._generate_semantic_explain(
                question,
                retrieved_chunks,
            )

        return result

    # =====================================================
    # Internal helpers
    # =====================================================

    def _active_prompt(self, category: str) -> str:
        """
        Resolve active prompt key from prompt_versions.yaml.
        """
        try:
            return (
                self.prompt_versions["prompts"][
                    category
                ]["active"]
            )
        except KeyError as exc:
            raise ValueError(
                f"No active prompt defined for '{category}'"
            ) from exc

    def _generate_semantic_explain(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """
        Generate explainability for retrieved context.
        """

        context_text = (
            self.context_builder.build_context(
                retrieved_chunks
            )
        )

        prompt_key = self._active_prompt(
            "semantic_explain"
        )

        prompt = self.prompt_manager.render(
            key=prompt_key,
            variables={
                "question": question,
                "context": context_text,
            },
        )

        response = self.answer_generator.llm.invoke(
            prompt
        )

        return (
            response.content
            if hasattr(response, "content")
            else str(response)
        )
