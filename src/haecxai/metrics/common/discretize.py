from __future__ import annotations
import numpy as np

def discretize_array(arr: np.ndarray, num_bins: int = 20) -> np.ndarray:
    """
    Utility for: compute_simplicity, compute_fidelity

    Uniformly discretize a continuous array into num_bins.
    If min == max -> returns zeros.
    """
    if np.min(arr) == np.max(arr):
        return np.zeros_like(arr)

    bin_edges = np.linspace(np.min(arr), np.max(arr), num_bins + 1)
    binned_arr = np.zeros_like(arr)

    for i in range(num_bins):
        mask = (arr >= bin_edges[i]) & (arr < bin_edges[i + 1])
        binned_arr[mask] = i

    binned_arr[arr == np.max(arr)] = num_bins - 1
    return binned_arr
