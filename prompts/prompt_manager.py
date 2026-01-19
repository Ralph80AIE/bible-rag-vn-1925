"""
prompt_manager.py

Centralized prompt loading, validation, rendering, and versioning
for Bible RAG system (Vietnamese 1925)

Design principles:
- Prompt-as-configuration (YAML)
- Strict separation from business logic
- Safe rendering (no silent missing variables)
- Version-aware
"""

from typing import Dict, Any, Optional
import os
import yaml
import logging

from src.core.logger import get_logger

logger = get_logger(__name__)


class PromptNotFoundError(Exception):
    pass


class PromptVariableError(Exception):
    pass


class PromptManager:
    """
    Load, manage, and render prompt templates from YAML
    """

    def __init__(
        self,
        prompt_file: str,
        enable_cache: bool = True,
    ):
        """
        Parameters
        ----------
        prompt_file:
            Path to prompt_templates.yaml
        enable_cache:
            Cache prompts in memory (recommended)
        """

        self.prompt_file = prompt_file
        self.enable_cache = enable_cache
        self._prompt_cache: Dict[str, Dict[str, Any]] = {}

        self._load_prompts()

    # ---------------------------------------------------------
    # Load & validation
    # ---------------------------------------------------------

    def _load_prompts(self) -> None:
        """
        Load prompt YAML into memory
        """

        if not os.path.exists(self.prompt_file):
            raise FileNotFoundError(
                f"Prompt file not found: {self.prompt_file}"
            )

        logger.info(f"Loading prompt templates from {self.prompt_file}")

        with open(self.prompt_file, "r", encoding="utf-8") as f:
            raw_data = yaml.safe_load(f)

        if not isinstance(raw_data, dict):
            raise ValueError("Prompt YAML must be a dictionary")

        self.meta = raw_data.get("meta", {})
        self.prompts = {
            k: v for k, v in raw_data.items() if k != "meta"
        }

        if not self.prompts:
            raise ValueError("No prompt templates found")

        logger.info(
            f"Loaded {len(self.prompts)} prompt templates"
        )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def list_prompts(self) -> Dict[str, str]:
        """
        List available prompt keys and descriptions
        """

        return {
            key: value.get("description", "")
            for key, value in self.prompts.items()
        }

    def render(
        self,
        key: str,
        variables: Dict[str, Any],
    ) -> str:
        """
        Render prompt with variables

        Parameters
        ----------
        key:
            Prompt key (e.g. rag_answer_v1)
        variables:
            Dict of variables for injection

        Returns
        -------
        str:
            Final rendered prompt
        """

        prompt = self._get_prompt(key)

        system_prompt = prompt.get("system", "").strip()
        user_prompt = prompt.get("user", "").strip()

        rendered_system = self._render_text(
            system_prompt, variables
        )
        rendered_user = self._render_text(
            user_prompt, variables
        )

        return self._format_chat_prompt(
            system=rendered_system,
            user=rendered_user,
        )

    # ---------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------

    def _get_prompt(self, key: str) -> Dict[str, Any]:
        """
        Retrieve prompt by key (with cache)
        """

        if key in self._prompt_cache:
            return self._prompt_cache[key]

        if key not in self.prompts:
            raise PromptNotFoundError(
                f"Prompt '{key}' not found"
            )

        prompt = self.prompts[key]

        self._validate_prompt(prompt, key)

        if self.enable_cache:
            self._prompt_cache[key] = prompt

        return prompt

    @staticmethod
    def _validate_prompt(
        prompt: Dict[str, Any],
        key: str,
    ) -> None:
        """
        Validate prompt schema
        """

        if "system" not in prompt:
            raise ValueError(
                f"Prompt '{key}' missing 'system' field"
            )

        if "user" not in prompt:
            raise ValueError(
                f"Prompt '{key}' missing 'user' field"
            )

    @staticmethod
    def _render_text(
        template: str,
        variables: Dict[str, Any],
    ) -> str:
        """
        Safe variable substitution using {{var}} syntax
        """

        rendered = template

        for name, value in variables.items():
            rendered = rendered.replace(
                f"{{{{{name}}}}}",
                str(value),
            )

        # Detect unreplaced placeholders
        if "{{" in rendered or "}}" in rendered:
            unresolved = [
                part for part in rendered.split()
                if part.startswith("{{") and part.endswith("}}")
            ]
            if unresolved:
                raise PromptVariableError(
                    f"Unresolved prompt variables: {unresolved}"
                )

        return rendered

    @staticmethod
    def _format_chat_prompt(
        system: str,
        user: str,
    ) -> str:
        """
        Combine system & user messages into a single prompt string

        NOTE:
        - Compatible with LangChain Chat models
        - Also works with simple LLM.invoke(str)
        """

        if system:
            return f"{system}\n\n{user}"

        return user
