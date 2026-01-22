"""
Faithfulness metrics.

Avoid torch import at module import-time (Windows DLL crash prevention).
"""

from importlib import import_module
from typing import Any

__all__ = [
    "compute_faithfulness",
    "compute_faithfulness_correlation",
]

_LAZY_EXPORTS = {
    "compute_faithfulness": "haecxai.metrics.faithfulness.faithfulness_masking",
    "compute_faithfulness_correlation": "haecxai.metrics.faithfulness.faithfulness_correlation",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod = import_module(_LAZY_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
