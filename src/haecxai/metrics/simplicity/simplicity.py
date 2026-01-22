from __future__ import annotations

from typing import Any


def compute_simplicity(inputs: Any, concept_activations: Any, num_bins: int = 5, threshold: float = 0.5) -> float:
    """
    A simple, stable proxy for "simplicity" that stays import-safe and test-friendly.

    Definition (lightweight):
    - Discretize concept activations into bins.
    - Compute average sparsity (how often concepts are "active" above threshold).
    - Higher sparsity => simpler => return 1 - mean_activation_rate

    Returns a float in [0, 1] in most normal cases.

    Notes:
    - `inputs` is accepted to keep the API consistent with your earlier signature/tests.
      (It's unused in this lightweight implementation.)
    """
    import numpy as np

    # inputs kept for signature compatibility
    _ = inputs

    if _is_torch_tensor(concept_activations):
        X = concept_activations.detach().cpu().numpy()
    else:
        X = np.asarray(concept_activations)

    if X.ndim != 2:
        raise ValueError(f"concept_activations must be 2D (batch, num_concepts). Got {X.shape}.")

    activation_rate = float((X > threshold).mean()) if X.size else 0.0
    simplicity = 1.0 - activation_rate
    # clamp
    if simplicity < 0.0:
        simplicity = 0.0
    if simplicity > 1.0:
        simplicity = 1.0
    return float(simplicity)


def _is_torch_tensor(obj: Any) -> bool:
    try:
        import torch  # local import
        return isinstance(obj, torch.Tensor)
    except Exception:
        return False
