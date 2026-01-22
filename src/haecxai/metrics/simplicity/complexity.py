from __future__ import annotations

from typing import Any


def compute_complexity(attributions: Any) -> float:
    """
    Complexity = mean entropy of normalized |attributions| per sample, normalized by log(d).
    Accepts torch tensor or numpy-like.
    """
    import numpy as np

    if _is_torch_tensor(attributions):
        arr = attributions.detach().cpu().numpy()
    else:
        arr = np.asarray(attributions)

    if arr.ndim < 2:
        raise ValueError(f"attributions must have a batch dimension. Got shape {arr.shape}.")

    b = arr.shape[0]
    flat = arr.reshape(b, -1)

    vals = []
    for i in range(b):
        a = np.abs(flat[i]).astype(float)
        s = float(a.sum())
        if s <= 0:
            vals.append(0.0)
            continue

        p = a / s
        eps = 1e-12
        h = float(-(p * np.log(p + eps)).sum())

        d = p.size
        denom = float(np.log(d)) if d > 1 else 1.0
        vals.append(h / denom if denom > 0 else 0.0)

    return float(np.mean(vals)) if vals else 0.0


def _is_torch_tensor(obj: Any) -> bool:
    try:
        import torch
        return isinstance(obj, torch.Tensor)
    except Exception:
        return False
