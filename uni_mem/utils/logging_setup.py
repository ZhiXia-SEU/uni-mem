"""Shared logging setup for the network-driven entry scripts (eval + SFT data
generation).

Keeps uni_mem.* at INFO while silencing per-request noise from httpx and the
info-level chatter mem0/qdrant emit on every add/search.
"""
from __future__ import annotations

import logging

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "openai",
    "mem0",
    "qdrant_client",
)


def configure_eval_logging(level: int = logging.INFO) -> None:
    """Install a root handler and mute third-party per-request chatter."""
    logging.basicConfig(level=level, format="%(asctime)s [%(name)s] %(message)s")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
