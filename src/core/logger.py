"""
Logging Utility

Purpose:
- Provide consistent, structured logging across the system
- Support console and file logging
- Be configurable via environment variables

Design Principles:
- Single logger per module
- Avoid duplicate handlers
- Production-ready defaults
"""

import logging
import os
import sys
from logging import Logger
from pathlib import Path
from typing import Optional


# --------------------------------------------------
# Configuration (ENV-based)
# --------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv(
    "LOG_FORMAT",
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
LOG_DATEFMT = os.getenv("LOG_DATEFMT", "%Y-%m-%d %H:%M:%S")

LOG_TO_FILE = os.getenv("LOG_TO_FILE", "false").lower() in ("1", "true", "yes")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", "logs/app.log")

# Prevent overly verbose logs from dependencies
THIRD_PARTY_LOG_LEVEL = os.getenv("THIRD_PARTY_LOG_LEVEL", "WARNING").upper()


# --------------------------------------------------
# Internal helpers
# --------------------------------------------------

def _ensure_log_dir(path: str):
    log_path = Path(path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)


def _configure_root_logger():
    """
    Configure root logger only once.
    """
    root = logging.getLogger()

    if root.handlers:
        return

    root.setLevel(LOG_LEVEL)

    formatter = logging.Formatter(
        fmt=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # File handler (optional)
    if LOG_TO_FILE:
        _ensure_log_dir(LOG_FILE_PATH)
        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Reduce noise from third-party libraries
    for lib in ("urllib3", "requests", "httpx", "openai", "pinecone"):
        logging.getLogger(lib).setLevel(THIRD_PARTY_LOG_LEVEL)


# --------------------------------------------------
# Public API
# --------------------------------------------------

def get_logger(
    name: Optional[str] = None,
) -> Logger:
    """
    Get a configured logger instance.

    Args:
        name: Module name (__name__)

    Returns:
        logging.Logger
    """
    _configure_root_logger()
    return logging.getLogger(name)


# --------------------------------------------------
# Optional: structured logging helper
# --------------------------------------------------

def log_event(
    logger: Logger,
    event: str,
    **fields,
):
    """
    Log a structured event.

    Example:
        log_event(logger, "index_completed", total=100, duration=12.3)
    """
    payload = {"event": event}
    payload.update(fields)

    message = " | ".join(f"{k}={v}" for k, v in payload.items())
    logger.info(message)
