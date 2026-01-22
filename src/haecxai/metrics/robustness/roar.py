from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Union

from ..common.masking import mask_inputs

def compute_roar_curve(
    model: nn.Module,
    train_loader,
    test_loader,
    explainer_fn,
    removal_ratios: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
    masking_strategy: str = "zero",
    model_class=None,
    epochs: int = 5,
    save_dir: Union[str, Path, None] = None,
) -> Dict[float, float]:
    """
    ROAR curve: for each removal ratio r:
      - mask train samples by top-r fraction (per explainer_fn on the original model)
      - retrain a fresh model
      - evaluate on test
    Returns dict {r: test_accuracy}.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim

    device = next(model.parameters()).device
    if model_class is None:
        raise ValueError("model_class must be provided for ROAR")

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    model.eval()

    # baseline accuracy on clean test
    with torch.no_grad():
        total, correct = 0, 0
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = (out > 0.5).int().squeeze() if out.shape[1] == 1 else out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        clean_test_acc = 100.0 * correct / total

    accuracies: Dict[float, float] = {0.0: clean_test_acc}

    for ratio in removal_ratios:
        new_model = model_class().to(device)
        criterion = nn.BCELoss() if hasattr(new_model, "sigmoid_output") else nn.CrossEntropyLoss()
        optimizer = optim.Adam(new_model.parameters(), lr=0.001)

        for epoch in range(epochs):
            new_model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)

                with torch.no_grad():
                    expl_inp = x.clone().detach()
                    expl_inp.requires_grad = True
                    heatmaps = explainer_fn(model, expl_inp)

                masked_x = mask_inputs(x, heatmaps, ratio, strategy=masking_strategy)

                optimizer.zero_grad()
                out = new_model(masked_x)
                loss = criterion(out.squeeze(), y.float()) if out.shape[1] == 1 else criterion(out, y)
                loss.backward()
                optimizer.step()

            if save_dir is not None:
                ckpt = save_dir / f"roar_{int(ratio*100)}pct_epoch_{epoch+1}.pth"
                torch.save(new_model.state_dict(), ckpt)

        new_model.eval()
        with torch.no_grad():
            total, correct = 0, 0
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = new_model(x)
                pred = (out > 0.5).int().squeeze() if out.shape[1] == 1 else out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        accuracies[ratio] = 100.0 * correct / total

    return accuracies
