from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "compute_sensitivity",
    "compute_avg_sensitivity",
    "compute_max_sensitivity",
]

def __getattr__(name: str) -> Any:
    mod = import_module("haecxai.metrics.sensitivity.sensitivity")
    if name in __all__:
        return getattr(mod, name)
    raise AttributeError(name)
