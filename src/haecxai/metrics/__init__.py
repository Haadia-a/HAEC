"""
haecxai.metrics

Top-level metrics package. This file should not import torch at import-time.
Subpackages use lazy exports to avoid Windows DLL load crashes.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "faithfulness",
    "correctness",
    "sensitivity",
    "robustness",
    "completeness",
    "simplicity",
    "common",
]

_SUBPKGS = {
    "faithfulness": "haecxai.metrics.faithfulness",
    "correctness": "haecxai.metrics.correctness",
    "sensitivity": "haecxai.metrics.sensitivity",
    "robustness": "haecxai.metrics.robustness",
    "completeness": "haecxai.metrics.completeness",
    "simplicity": "haecxai.metrics.simplicity",
    "common": "haecxai.metrics.common",
}


def __getattr__(name: str) -> Any:
    if name in _SUBPKGS:
        return import_module(_SUBPKGS[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
