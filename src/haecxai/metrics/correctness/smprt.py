from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity as ssim

from ..common.randomization import create_randomized_model

def compute_sMPRT(
    model: nn.Module,
    inputs: torch.Tensor,
    explainer_fn,
    n_noise_samples: int = 10,
    randomize_layers=None,
    noise_std: float = 0.1,
    similarity_metric: str = "cosine",
) -> float:
    r"""
    Smooth Model Parameter Randomization Test (sMPRT).

    Score = 1 - avg_similarity( smoothed_expl(original), smoothed_expl(randomized) ).
    """
    import torch
    import torch.nn as nn

    device = inputs.device
    batch_size = inputs.size(0)

    randomized_model = create_randomized_model(model, randomize_layers)
    randomized_model.to(device).eval()
    model.eval()

    orig_explanations = []
    rand_explanations = []

    for i in range(batch_size):
        x = inputs[i : i + 1]

        noisy_samples = []
        for _ in range(n_noise_samples):
            noise = noise_std * torch.randn_like(x)
            noisy_input = (x + noise).clone().detach()
            noisy_input.requires_grad = True
            noisy_samples.append(noisy_input)

        noisy_batch = torch.cat(noisy_samples, dim=0)

        orig_expl_batch = explainer_fn(model, noisy_batch)
        rand_expl_batch = explainer_fn(randomized_model, noisy_batch)

        orig_explanations.append(torch.mean(orig_expl_batch.detach(), dim=0, keepdim=True))
        rand_explanations.append(torch.mean(rand_expl_batch.detach(), dim=0, keepdim=True))

    orig_explanations = torch.cat(orig_explanations, dim=0)
    rand_explanations = torch.cat(rand_explanations, dim=0)

    sims = []
    for i in range(batch_size):
        orig = orig_explanations[i].cpu().numpy()
        rand = rand_explanations[i].cpu().numpy()

        if similarity_metric == "cosine":
            of = orig.flatten()
            rf = rand.flatten()
            on = np.linalg.norm(of)
            rn = np.linalg.norm(rf)
            sims.append(float(np.dot(of, rf) / (on * rn)) if (on > 0 and rn > 0) else 0.0)

        elif similarity_metric == "ssim":
            if orig.ndim == 3:
                o = np.mean(orig, axis=0) if orig.shape[0] == 3 else orig[0]
                r = np.mean(rand, axis=0) if rand.shape[0] == 3 else rand[0]
                o_min, o_max = o.min(), o.max()
                r_min, r_max = r.min(), r.max()
                if o_max > o_min and r_max > r_min:
                    o = (o - o_min) / (o_max - o_min)
                    r = (r - r_min) / (r_max - r_min)
                    sims.append(float(ssim(o, r, data_range=1.0)))
                else:
                    sims.append(0.0)
            else:
                sims.append(0.0)
        else:
            raise ValueError(f"Unsupported similarity metric: {similarity_metric}")

    return float(1.0 - float(np.mean(sims)))
