"""
answer_generator.py

Generate final answers for Bible RAG system
(Vietnamese Bible 1925)

Responsibilities:
- Load answer-generation prompt
- Inject retrieved context
- Call LLM
- Enforce grounding & fallback logic
"""

from typing import List, Dict, Any, Optional
import logging

from src.core.logger import get_logger
from src.rag.prompt_manager import PromptManager
from src.rag.context_builder import ContextBuilder


logger = get_logger(__name__)


class AnswerGenerator:
    """
    Final answer generation layer in RAG pipeline
    """

    def __init__(
        self,
        llm,
        prompt_manager: PromptManager,
        context_builder: ContextBuilder,
        answer_prompt_key: str = "rag_answer_v1",
        fallback_prompt_key: str = "insufficient_context_v1",
        min_context_length: int = 50,
    ):
        """
        Parameters
        ----------
        llm:
            Chat LLM instance (OpenAI / Azure / local)
        prompt_manager:
            Loads and renders prompts from YAML
        context_builder:
            Builds textual context from retrieved chunks
        answer_prompt_key:
            Prompt key for answer generation
        fallback_prompt_key:
            Prompt key when context is insufficient
        min_context_length:
            Minimal character length to consider context usable
        """

        self.llm = llm
        self.prompt_manager = prompt_manager
        self.context_builder = context_builder
        self.answer_prompt_key = answer_prompt_key
        self.fallback_prompt_key = fallback_prompt_key
        self.min_context_length = min_context_length

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate grounded answer based on retrieved chunks

        Returns
        -------
        dict:
            {
                "answer": str,
                "used_context": bool,
                "context_size": int,
                "prompt_key": str
            }
        """

        logger.info("Generating answer")

        context_text = self.context_builder.build_context(
            retrieved_chunks
        )

        if not self._is_context_sufficient(context_text):
            logger.warning("Insufficient context detected")
            answer = self._generate_fallback_answer(
                question=question,
                context=context_text,
            )
            return {
                "answer": answer,
                "used_context": False,
                "context_size": len(context_text),
                "prompt_key": self.fallback_prompt_key,
            }

        answer = self._generate_grounded_answer(
            question=question,
            context=context_text,
        )

        return {
            "answer": answer,
            "used_context": True,
            "context_size": len(context_text),
            "prompt_key": self.answer_prompt_key,
        }

    # ---------------------------------------------------------
    # Internal methods
    # ---------------------------------------------------------

    def _generate_grounded_answer(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Generate answer strictly grounded in context
        """

        prompt = self.prompt_manager.render(
            key=self.answer_prompt_key,
            variables={
                "question": question,
                "context": context,
            },
        )

        logger.debug("Calling LLM with grounded answer prompt")

        response = self.llm.invoke(prompt)

        return self._extract_text(response)

    def _generate_fallback_answer(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Generate safe fallback when context is insufficient
        """

        prompt = self.prompt_manager.render(
            key=self.fallback_prompt_key,
            variables={
                "question": question,
                "context": context or "(Không có dữ liệu phù hợp)",
            },
        )

        logger.debug("Calling LLM with fallback prompt")

        response = self.llm.invoke(prompt)

        return self._extract_text(response)

    # ---------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------

    def _is_context_sufficient(self, context: str) -> bool:
        """
        Determine if retrieved context is sufficient for answering
        """

        if not context:
            return False

        if len(context.strip()) < self.min_context_length:
            return False

        return True

    @staticmethod
    def _extract_text(response) -> str:
        """
        Normalize LLM response
        """

        if isinstance(response, str):
            return response.strip()

        if hasattr(response, "content"):
            return response.content.strip()

        if isinstance(response, dict) and "content" in response:
            return str(response["content"]).strip()

        return str(response).strip()
