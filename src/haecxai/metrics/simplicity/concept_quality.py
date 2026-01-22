from __future__ import annotations

from importlib import import_module
from typing import Any, Dict


def concept_quality(
    inputs: Any,
    concept_activations: Any,
    labels: Any,
    num_bins: int = 5,
    threshold: float = 0.5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Convenience wrapper that bundles simplicity-style concept metrics.

    Returns a dict with keys:
      - simplicity
      - broadness
      - activation_rates
      - fidelity
      - complexity

    Notes:
    - Keeps import-time light: metric functions are imported lazily inside the call.
    - Works with torch tensors / numpy arrays as long as underlying metric funcs support them.
    """
    compute_simplicity = getattr(import_module("haecxai.metrics.simplicity.simplicity"), "compute_simplicity")
    compute_broadness = getattr(import_module("haecxai.metrics.simplicity.broadness"), "compute_broadness")
    compute_fidelity = getattr(import_module("haecxai.metrics.simplicity.fidelity"), "compute_fidelity")
    compute_complexity = getattr(import_module("haecxai.metrics.simplicity.complexity"), "compute_complexity")

    simp = compute_simplicity(inputs, concept_activations, num_bins=num_bins)
    broad, activation_rates = compute_broadness(concept_activations, threshold=threshold)
    fid = compute_fidelity(concept_activations, labels)
    comp = compute_complexity(concept_activations)

    out: Dict[str, Any] = {
        "simplicity": simp,
        "broadness": broad,
        "concept_activation_rates": activation_rates,  # <- test expects this name
        "fidelity": fid,
        "complexity": comp,
    }


    if verbose:
        # Keep it simple / readable for debugging
        print(
            "concept_quality:",
            {k: (v if not hasattr(v, "shape") else f"shape={v.shape}") for k, v in out.items()},
        )

    return out
