from __future__ import annotations

from typing import Dict, Sequence
import numpy as np

def compute_road(
    concept_activations: torch.Tensor,
    model: nn.Module,
    labels: torch.Tensor,
    removal_fractions: Sequence[float] = (...,),
    random_seed: int = 42,
) -> Dict[float, float]:
    """
    ROAD (Remove And Debias) on concept space.

    For each fraction r:
      - select top-r concepts by mean activation
      - replace those concepts with values sampled from other samples
      - evaluate downstream model accuracy
    """

    import torch
    import torch.nn as nn

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = concept_activations.device
    model.to(device).eval()

    batch_size, num_concepts = concept_activations.shape
    importance = torch.mean(concept_activations, dim=0)
    sorted_concepts = sorted([(i, importance[i].item()) for i in range(num_concepts)], key=lambda x: x[1], reverse=True)

    # baseline
    with torch.no_grad():
        z = concept_activations.to(next(model.parameters()).device)
        out = model(z)
        pred = (out > 0.5).int().squeeze() if out.shape[1] == 1 else out.argmax(1)
        y = labels.to(pred.device)
        base = 100.0 * (pred == y).sum().item() / batch_size

    accuracies: Dict[float, float] = {0.0: base}

    for frac in removal_fractions:
        n_remove = int(frac * num_concepts)
        if n_remove == 0:
            continue

        remove_idx = [c for c, _ in sorted_concepts[:n_remove]]
        modified = concept_activations.clone()

        for i in range(batch_size):
            for c in remove_idx:
                choices = list(range(batch_size))
                choices.remove(i)
                if choices:
                    j = np.random.choice(choices)
                    modified[i, c] = concept_activations[j, c]
                else:
                    modified[i, c] = concept_activations[i, c] + 0.1 * torch.randn((), device=device)

        with torch.no_grad():
            z = modified.to(next(model.parameters()).device)
            out = model(z)
            pred = (out > 0.5).int().squeeze() if out.shape[1] == 1 else out.argmax(1)
            acc = 100.0 * (pred == y).sum().item() / batch_size

        accuracies[frac] = acc

    return accuracies
