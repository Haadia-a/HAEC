from __future__ import annotations

from typing import Any, List, Tuple


def compute_morf_curve(
    model: Any,
    inputs: Any,
    attributions: Any,
    targets: Any = None,
    steps: int = 10,
) -> Tuple[List[float], List[float]]:
    """
    Minimal MORF curve:
    progressively masks top-attributed features and measures average score drop.
    Returns (fractions_masked, avg_drop_scores).
    """
    import torch

    model.eval()
    x = inputs.clone()
    attr = attributions.clone()

    B = x.size(0)
    flat_attr = attr.view(B, -1).abs()
    flat_x = x.view(B, -1)

    with torch.no_grad():
        base_out = model(x)
        if base_out.ndim == 2 and base_out.size(1) == 1:
            base_score = base_out.squeeze(1)
        else:
            if targets is None:
                base_score = base_out.max(dim=1).values
            else:
                base_score = base_out.gather(1, targets.view(-1, 1)).squeeze(1)

    total = flat_attr.size(1)
    fractions: List[float] = []
    drops: List[float] = []

    for i in range(1, max(1, steps) + 1):
        frac = i / steps
        k = max(1, int(frac * total))

        idx = torch.topk(flat_attr, k=k, dim=1).indices
        masked = flat_x.clone()
        masked.scatter_(1, idx, 0.0)
        masked_x = masked.view_as(x)

        with torch.no_grad():
            out_m = model(masked_x)
            if out_m.ndim == 2 and out_m.size(1) == 1:
                score_m = out_m.squeeze(1)
            else:
                if targets is None:
                    score_m = out_m.max(dim=1).values
                else:
                    score_m = out_m.gather(1, targets.view(-1, 1)).squeeze(1)

        drop = (base_score - score_m).mean().item()
        fractions.append(frac)
        drops.append(float(drop))

    return fractions, drops
