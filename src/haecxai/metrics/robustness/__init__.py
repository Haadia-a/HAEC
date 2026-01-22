from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["compute_morf_curve", "compute_roar_curve"]

_LAZY_EXPORTS = {
    "compute_morf_curve": "haecxai.metrics.robustness.morf",
    "compute_roar_curve": "haecxai.metrics.robustness.roar",
}

def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(_LAZY_EXPORTS[name])
    attr = getattr(mod, name)
    globals()[name] = attr
    return attr
