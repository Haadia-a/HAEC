from __future__ import annotations

def mask_inputs(
    inputs: torch.Tensor,
    heatmaps: torch.Tensor,
    percent: float,
    strategy: str = "zero",
) -> torch.Tensor:
    """
    Utility for: MoRF, ROAR, some robustness-style analyses

    Mask input features based on heatmap importance.

    percent: p ∈ [0,1] fraction of pixels with largest |heatmap| to replace.
    strategy: "zero" | "mean" | "blur"
    """
    import torch
    from torchvision.transforms.functional import gaussian_blur

    masked_inputs = inputs.clone()
    batch_size = inputs.size(0)

    for i in range(batch_size):
        img = inputs[i]
        heatmap = heatmaps[i]

        importance = torch.abs(heatmap)
        if importance.dim() > 2:  # [C,H,W] -> sum channels
            importance = importance.sum(0)

        flat_importance = importance.view(-1)
        num_pixels = flat_importance.numel()
        k = int(num_pixels * percent)

        if k <= 0:
            continue

        _, indices = torch.topk(flat_importance, k=k)

        mask = torch.ones_like(flat_importance)
        mask[indices] = 0

        if img.dim() == 3:
            mask = mask.view(importance.shape).unsqueeze(0).expand_as(img)
        else:
            mask = mask.view(importance.shape)

        mask = mask.to(img.device)

        if strategy == "zero":
            masked_inputs[i] = img * mask
        elif strategy == "mean":
            means = torch.mean(img, dim=(1, 2), keepdim=True).to(img.device)
            masked_inputs[i] = img * mask + means * (1 - mask)
        elif strategy == "blur":
            blurred = gaussian_blur(
                img.unsqueeze(0), kernel_size=[11, 11], sigma=[5.0, 5.0]
            ).squeeze(0).to(img.device)
            masked_inputs[i] = img * mask + blurred * (1 - mask)
        else:
            raise ValueError(f"Unknown masking strategy: {strategy}")

    return masked_inputs
