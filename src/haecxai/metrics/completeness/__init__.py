from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "compute_conceptshap",
    "compute_completeness_score",
    "compute_road"
]

def __getattr__(name: str) -> Any:
    if name == "compute_conceptshap":
        return getattr(import_module("haecxai.metrics.completeness.conceptshap"), name)
    if name == "compute_completeness_score":
        return getattr(import_module("haecxai.metrics.completeness.completeness_score"), name)
    raise AttributeError(name)
