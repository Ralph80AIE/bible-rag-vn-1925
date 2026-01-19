"""
Configuration Loader

Responsibilities:
- Load configuration files (YAML / JSON)
- Support environment variable overrides
- Cache loaded configs
- Provide safe access for pipelines and services

Design Principles:
- Explicit is better than implicit
- Fail fast on missing config
- Production-friendly
"""

import os
import json
import yaml
from pathlib import Path
from typing import Any, Dict
from functools import lru_cache

from src.core.logger import get_logger

logger = get_logger(__name__)


class ConfigError(Exception):
    """Raised when configuration loading fails."""


# --------------------------------------------------
# Path resolution
# --------------------------------------------------

def _get_project_root() -> Path:
    """
    Resolve project root directory.
    Assumes config_loader.py is at: src/core/config_loader.py
    """
    return Path(__file__).resolve().parents[2]


def _resolve_config_path(config_path: str) -> Path:
    """
    Resolve absolute path for a config file.
    """
    root = _get_project_root()
    path = root / config_path

    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    return path


# --------------------------------------------------
# Loaders
# --------------------------------------------------

def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_file(path: Path) -> Dict[str, Any]:
    if path.suffix in {".yaml", ".yml"}:
        return _load_yaml(path)
    elif path.suffix == ".json":
        return _load_json(path)
    else:
        raise ConfigError(
            f"Unsupported config format: {path.suffix}. "
            "Supported formats: .yaml, .yml, .json"
        )


# --------------------------------------------------
# Environment override
# --------------------------------------------------

def _apply_env_overrides(config: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """
    Override config values using environment variables.

    Convention:
      CONFIG__SECTION__KEY=value

    Example:
      DATABASE__HOST=localhost
      EMBEDDING__BATCH_SIZE=64
    """
    for key, value in config.items():
        env_key = f"{prefix}{key}".upper()

        if isinstance(value, dict):
            config[key] = _apply_env_overrides(
                value, prefix=f"{env_key}__"
            )
        else:
            if env_key in os.environ:
                raw = os.environ[env_key]
                config[key] = _cast_env_value(raw, value)
                logger.info(
                    f"Config override from ENV: {env_key}={raw}"
                )

    return config


def _cast_env_value(raw: str, original: Any) -> Any:
    """
    Cast environment variable to original type if possible.
    """
    if isinstance(original, bool):
        return raw.lower() in ("true", "1", "yes")
    if isinstance(original, int):
        return int(raw)
    if isinstance(original, float):
        return float(raw)
    return raw


# --------------------------------------------------
# Public API
# --------------------------------------------------

@lru_cache(maxsize=32)
def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration file with caching and env override.

    Args:
        config_path: Relative path from project root
                     e.g. "config/database.yaml"

    Returns:
        Dictionary config
    """
    try:
        path = _resolve_config_path(config_path)
        logger.info(f"Loading config: {path}")

        config = _load_file(path)
        config = _apply_env_overrides(config)

        return config

    except Exception as exc:
        logger.exception("Failed to load configuration")
        raise ConfigError(str(exc)) from exc


def reload_config():
    """
    Clear config cache (useful for tests).
    """
    load_config.cache_clear()
    logger.info("Config cache cleared")
