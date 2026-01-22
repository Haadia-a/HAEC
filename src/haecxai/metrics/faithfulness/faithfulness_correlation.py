from __future__ import annotations

from typing import Any


def compute_faithfulness_correlation(
    model: Any,
    inputs: "Any",
    targets: "Any",
    attributions: "Any",
    n_samples: int = 10,
    subset_size: int = 5,
) -> float:
    """
    Faithfulness Correlation (Bhatt-style random subsets).

    For random subsets S:
      a_S = sum_{i in S} |attr_i|
      Δf_S = f(x)_t - f(x_masked)_t
    Return Spearman correlation between a_S and Δf_S (averaged over batch).

    Notes:
      - Torch is imported only inside the function.
      - This is stable for unit testing (not optimized).
    """
    import torch

    model.eval()
    b = inputs.size(0)
    flat_attr = attributions.view(b, -1).abs()
    flat_inp = inputs.view(b, -1)

    d = flat_inp.size(1)
    m = max(1, min(int(subset_size), d))

    def target_score(out: torch.Tensor) -> torch.Tensor:
        if out.ndim == 2 and out.size(1) > 1:
            return out[torch.arange(out.size(0)), targets]
        return out.view(-1)

    with torch.no_grad():
        base = target_score(model(inputs))

        corrs = []
        for _ in range(int(n_samples)):
            # random subset indices for each sample
            idx = torch.randint(low=0, high=d, size=(b, m), device=inputs.device)

            masked = flat_inp.clone()
            for i in range(b):
                masked[i, idx[i]] = 0.0
            masked_inputs = masked.view_as(inputs)
            masked_score = target_score(model(masked_inputs))

            a_s = torch.gather(flat_attr, 1, idx).sum(dim=1)
            df = (base - masked_score)

            # Spearman via rank correlation (simple, stable)
            a_rank = torch.argsort(torch.argsort(a_s))
            df_rank = torch.argsort(torch.argsort(df))
            a_rank = a_rank.float()
            df_rank = df_rank.float()

            a_rank = (a_rank - a_rank.mean()) / (a_rank.std() + 1e-12)
            df_rank = (df_rank - df_rank.mean()) / (df_rank.std() + 1e-12)
            corrs.append((a_rank * df_rank).mean().item())

    return float(sum(corrs) / len(corrs))
