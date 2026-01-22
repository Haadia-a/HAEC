"""
Common utilities shared across metric modules.

Important:
- This package MUST be import-safe even when optional deps (like torch) are unavailable
  or fail to initialize on the system (e.g., WinError 1114 DLL issues).
"""

from __future__ import annotations

__all__ = [
    "create_randomized_model",
]

# Guard torch import at import-time (torch may crash with WinError 1114 on some systems).
try:
    from .randomization import create_randomized_model  # noqa: F401
except Exception as e:  # includes OSError WinError 1114
    _TORCH_IMPORT_ERROR = e

    def create_randomized_model(*args, **kwargs):
        raise ImportError(
            "create_randomized_model() requires a working torch installation, but torch failed to import."
        ) from _TORCH_IMPORT_ERROR
