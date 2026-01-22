from __future__ import annotations
from typing import List
import numpy as np


def compute_sensitivity(
    attributions: torch.Tensor,
    perturbed_attributions: torch.Tensor,
) -> float:
    """
    Pairwise sensitivity:
        mean_i ||e_i - e'_i||_2 / ||e_i||_2
    """
    import torch

    batch_size = attributions.size(0)
    vals = []

    for i in range(batch_size):
        o = attributions[i].view(-1)
        p = perturbed_attributions[i].view(-1).to(o.device)

        d = torch.norm(o - p, p=2).item()
        n = torch.norm(o, p=2).item()

        vals.append(d / n if n > 0 else d)

    return float(np.mean(vals))


def compute_max_sensitivity(attributions_list: List[torch.Tensor]) -> float:
    """
    Maximum sensitivity over multiple perturbations.
    Expects [original, pert1, pert2, ...].
    """

    import torch

    original = attributions_list[0]
    batch_size = original.size(0)

    max_vals = torch.zeros(batch_size)

    for i in range(batch_size):
        o = original[i].view(-1)
        on = torch.norm(o, p=2).item()

        for j in range(1, len(attributions_list)):
            p = attributions_list[j][i].view(-1)
            d = torch.norm(o - p, p=2).item()
            max_vals[i] = max(max_vals[i], d / on if on > 0 else d)

    return float(max_vals.mean().item())


def compute_avg_sensitivity(*args) -> float:
    """
    Average sensitivity over multiple perturbations.

    Accepted calls:
        compute_avg_sensitivity([orig, pert1, pert2, ...])
        compute_avg_sensitivity(orig, [pert1, pert2, ...])
    """
    import torch

    if len(args) == 1:
        attributions_list = args[0]
        original = attributions_list[0]
        perturbed_list = attributions_list[1:]
    elif len(args) == 2:
        original, perturbed_list = args
    else:
        raise TypeError("Invalid arguments to compute_avg_sensitivity")

    batch_size = original.size(0)
    avg_vals = torch.zeros(batch_size)

    for i in range(batch_size):
        o = original[i].view(-1)
        on = torch.norm(o, p=2).item()

        s = 0.0
        for p_map in perturbed_list:
            p = p_map[i].view(-1)
            d = torch.norm(o - p, p=2).item()
            s += d / on if on > 0 else d

        avg_vals[i] = s / len(perturbed_list) if perturbed_list else 0.0

    return float(avg_vals.mean().item())
