"""Harness version registry.

``versions/<v>/__init__.py`` calls :func:`register` at import time; importing the
``versions`` package (done by ``harness/__init__.py``) triggers every version's
self-registration. Registration runs ``spec.validate()`` so a malformed fork
fails fast at import (E3).
"""
from __future__ import annotations

from .spec import HarnessSpec

_REGISTRY: dict[str, HarnessSpec] = {}


def register(name: str, spec: HarnessSpec) -> None:
    spec.validate()
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not spec:
        raise ValueError(f"harness {name!r} already registered with a different spec")
    _REGISTRY[name] = spec


def get_spec(name: str) -> HarnessSpec:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown harness version {name!r}; known: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def list_versions() -> list[str]:
    return sorted(_REGISTRY)
