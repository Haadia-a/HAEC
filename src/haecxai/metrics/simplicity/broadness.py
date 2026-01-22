from __future__ import annotations

from typing import Any, List, Tuple


def compute_broadness(concept_activations: Any, threshold: float = 0.5) -> Tuple[float, List[float]]:
    """
    Returns:
      broadness: mean activation rate across concepts
      activation_rates: list of per-concept activation rates

    activation rate for concept j = fraction of samples where act[:, j] > threshold
    """
    import numpy as np

    if _is_torch_tensor(concept_activations):
        x = concept_activations.detach().cpu().numpy()
    else:
        x = np.asarray(concept_activations)

    if x.ndim != 2:
        raise ValueError(f"concept_activations must be shape (batch, num_concepts). Got {x.shape}")

    activation_rates = (x > threshold).mean(axis=0).astype(float).tolist()
    broadness = float(np.mean(activation_rates)) if activation_rates else 0.0
    return broadness, activation_rates


def _is_torch_tensor(obj: Any) -> bool:
    try:
        import torch
        return isinstance(obj, torch.Tensor)
    except Exception:
        return False
