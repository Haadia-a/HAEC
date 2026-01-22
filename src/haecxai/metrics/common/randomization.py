from __future__ import annotations

import copy
from typing import Sequence


def create_randomized_model(model: nn.Module, randomize_layers: Sequence[int] | None = None) -> nn.Module:
    """
    Utility for: sMPRT, eMPRT

    Create a deep-copied model where selected parameterized layers are re-initialized.
    - weights: Xavier uniform
    - biases: zeros
    """
    import torch.nn as nn

    randomized_model = copy.deepcopy(model)

    modules_with_params: list[tuple[str, nn.Module]] = []
    for name, module in randomized_model.named_modules():
        if list(module.parameters()):
            modules_with_params.append((name, module))

    n_layers = len(modules_with_params)
    if randomize_layers is None:
        randomize_layers = list(range(n_layers))

    for idx in randomize_layers:
        if idx < n_layers:
            _, module = modules_with_params[idx]
            for param in module.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)

    return randomized_model
