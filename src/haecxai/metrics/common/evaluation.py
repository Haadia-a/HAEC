#lazy import for torch
from __future__ import annotations

def compute_accuracy(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Utility for: MoRF, ROAR

    Compute batch classification accuracy (0–100).
    """
    import torch
    import torch.nn as nn

    with torch.no_grad():
        inputs = inputs.to(next(model.parameters()).device)
        outputs = model(inputs)

        if outputs.shape[1] == 1:  # binary
            predictions = (outputs > 0.5).int().squeeze()
        else:
            _, predictions = torch.max(outputs, 1)

        targets = targets.to(predictions.device)
        correct = (predictions == targets).sum().item()
        return 100.0 * correct / targets.size(0)
