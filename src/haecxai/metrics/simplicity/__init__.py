"""
Simplicity-style (concept-quality) metrics.

Import-time rule:
- Do NOT import torch at module import time.
- Keep functions safe to import even if torch is broken on a system.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict

__all__ = [
    "compute_simplicity",
    "compute_broadness",
    "compute_fidelity",
    "compute_complexity",
    "concept_quality",
]


# --- Hard guarantee: concept_quality is CALLABLE at package level ---
def concept_quality(
    inputs: Any,
    concept_activations: Any,
    labels: Any,
    num_bins: int = 5,
    threshold: float = 0.5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Package-level wrapper to ensure `concept_quality` is a function, not a module.
    """
    fn = getattr(import_module("haecxai.metrics.simplicity.concept_quality"), "concept_quality")
    return fn(
        inputs=inputs,
        concept_activations=concept_activations,
        labels=labels,
        num_bins=num_bins,
        threshold=threshold,
        verbose=verbose,
    )


# --- Lazy exports for the rest (keeps import-time light) ---
_LAZY = {
    "compute_simplicity": "haecxai.metrics.simplicity.simplicity",
    "compute_broadness": "haecxai.metrics.simplicity.broadness",
    "compute_fidelity": "haecxai.metrics.simplicity.fidelity",
    "compute_complexity": "haecxai.metrics.simplicity.complexity",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod = import_module(_LAZY[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
