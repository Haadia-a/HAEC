from __future__ import annotations

from typing import Any


def compute_fidelity(concept_activations: Any, labels: Any, num_bins: int = 5) -> float:
    """
    Simple fidelity proxy:
    - Discretize each concept activation into `num_bins`.
    - Compute mutual information MI(concept_bin; label) per concept.
    - Return mean MI across concepts.

    This is lightweight and has no sklearn dependency.

    Args:
        concept_activations: (batch, num_concepts) torch tensor or ndarray-like
        labels: (batch,) torch tensor or ndarray-like (assumed discrete)
        num_bins: number of bins for discretization

    Returns:
        float: mean mutual information across concepts (>= 0)
    """
    import numpy as np

    if num_bins < 2:
        raise ValueError("num_bins must be >= 2")

    if _is_torch_tensor(concept_activations):
        X = concept_activations.detach().cpu().numpy()
    else:
        X = np.asarray(concept_activations)

    if _is_torch_tensor(labels):
        y = labels.detach().cpu().numpy()
    else:
        y = np.asarray(labels)

    if X.ndim != 2:
        raise ValueError(f"concept_activations must be 2D (batch, num_concepts). Got {X.shape}.")
    if y.ndim != 1:
        y = y.reshape(-1)

    n, c = X.shape
    if y.shape[0] != n:
        raise ValueError(f"labels length {y.shape[0]} must match batch size {n}")

    # Make labels discrete ids
    _, y_ids = np.unique(y, return_inverse=True)
    y_ids = y_ids.astype(int)
    y_k = int(y_ids.max()) + 1

    mi_vals = []
    for j in range(c):
        xj = X[:, j].astype(float)

        # discretize into bins using quantiles (robust)
        # If constant, all in one bin.
        if np.allclose(xj, xj[0]):
            x_bins = np.zeros(n, dtype=int)
            x_k = 1
        else:
            qs = np.linspace(0, 1, num_bins + 1)
            edges = np.quantile(xj, qs)
            # ensure strictly increasing edges (avoid repeated quantiles)
            edges = np.unique(edges)
            if edges.size <= 2:
                x_bins = np.zeros(n, dtype=int)
                x_k = 1
            else:
                # digitize into bins [1..] then shift to [0..]
                x_bins = np.digitize(xj, edges[1:-1], right=False).astype(int)
                x_k = int(x_bins.max()) + 1

        mi = _mutual_information(x_bins, x_k, y_ids, y_k)
        mi_vals.append(mi)

    return float(np.mean(mi_vals)) if mi_vals else 0.0


def _mutual_information(x: Any, x_k: int, y: Any, y_k: int) -> float:
    import numpy as np

    n = int(len(x))
    if n == 0:
        return 0.0

    # joint counts
    joint = np.zeros((x_k, y_k), dtype=float)
    for xi, yi in zip(x, y):
        joint[int(xi), int(yi)] += 1.0

    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)

    eps = 1e-12
    mi = 0.0
    for i in range(x_k):
        for j in range(y_k):
            pxy = joint[i, j]
            if pxy > 0:
                mi += float(pxy * np.log((pxy + eps) / (px[i, 0] * py[0, j] + eps)))
    return max(0.0, mi)


def _is_torch_tensor(obj: Any) -> bool:
    try:
        import torch  # local import
        return isinstance(obj, torch.Tensor)
    except Exception:
        return False
