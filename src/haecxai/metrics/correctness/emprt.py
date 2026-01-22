from __future__ import annotations

import numpy as np
from scipy.stats import entropy

from ..common.randomization import create_randomized_model

def compute_eMPRT(
    model: nn.Module,
    inputs: torch.Tensor,
    explainer_fn,
    entropy_method: str = "histogram",
) -> float:
    r"""
    Efficient Model Parameter Randomization Test (eMPRT).

    eMPRT = max(0, (E[c_rand]-E[c_orig]) / E[c_orig]).
    """
    import torch
    import torch.nn as nn

    device = inputs.device

    inp_orig = inputs.clone().detach()
    inp_orig.requires_grad = True
    orig_explanations = explainer_fn(model, inp_orig)

    randomized_model = create_randomized_model(model)
    randomized_model.to(device).eval()

    inp_rand = inputs.clone().detach()
    inp_rand.requires_grad = True
    rand_explanations = explainer_fn(randomized_model, inp_rand)

    orig_cs = []
    rand_cs = []

    for i in range(inputs.size(0)):
        o = np.abs(orig_explanations[i].detach().cpu().numpy().flatten())
        r = np.abs(rand_explanations[i].detach().cpu().numpy().flatten())

        if entropy_method == "histogram":
            oh, _ = np.histogram(o, bins=64, density=True)
            rh, _ = np.histogram(r, bins=64, density=True)
            oh = np.clip(oh, 1e-10, None); oh = oh / np.sum(oh)
            rh = np.clip(rh, 1e-10, None); rh = rh / np.sum(rh)
            orig_cs.append(entropy(oh))
            rand_cs.append(entropy(rh))

        elif entropy_method == "shannon":
            orig_cs.append(entropy(o / np.sum(o)) if np.sum(o) > 0 else 0.0)
            rand_cs.append(entropy(r / np.sum(r)) if np.sum(r) > 0 else 0.0)
        else:
            raise ValueError(f"Unsupported entropy method: {entropy_method}")

    o_avg = float(np.mean(orig_cs))
    r_avg = float(np.mean(rand_cs))

    if o_avg > 0:
        score = (r_avg - o_avg) / o_avg
    else:
        score = r_avg

    return float(max(0.0, score))
