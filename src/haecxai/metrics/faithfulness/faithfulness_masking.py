from __future__ import annotations

from typing import Any, Optional


def compute_faithfulness(
    model: Any,
    inputs: "Any",
    targets: "Any",
    attributions: "Any",
    k: Optional[int] = None,
    xai: str = "CRP",
    subset_size: Optional[int] = None,
    *args,
    **kwargs,
) -> float:
    """
    Masking-based Faithfulness (Most Relevant First).

    Parameters
    ----------
    k:
      Top-k features to mask (kept for backwards compatibility with your tests).
    subset_size:
      Alias for k (if provided, overrides k).

    Notes
    -----
    - Torch is imported only inside the function.
    - This is a minimal, stable implementation for testing.
    """
    import torch

    # alias handling
    if subset_size is not None:
        k_eff = int(subset_size)
    elif k is not None:
        k_eff = int(k)
    else:
        k_eff = 5

    model.eval()

    with torch.no_grad():
        # forward original
        out = model(inputs)
        # Assume binary or multiclass logits/probs; pick target score
        if out.ndim == 2 and out.size(1) > 1:
            base = out[torch.arange(out.size(0)), targets]
        else:
            base = out.view(-1)

        # flatten attribution + inputs
        b = inputs.size(0)
        flat_attr = attributions.view(b, -1).abs()
        flat_inp = inputs.view(b, -1)

        # top-k indices
        k_eff = max(1, min(k_eff, flat_attr.size(1)))
        idx = torch.topk(flat_attr, k=k_eff, dim=1, largest=True).indices

        # mask (zero-out) top-k
        masked = flat_inp.clone()
        for i in range(b):
            masked[i, idx[i]] = 0.0

        masked_inputs = masked.view_as(inputs)
        out_masked = model(masked_inputs)

        if out_masked.ndim == 2 and out_masked.size(1) > 1:
            masked_score = out_masked[torch.arange(out_masked.size(0)), targets]
        else:
            masked_score = out_masked.view(-1)

        drop = (base - masked_score).mean().item()

    return float(drop)
