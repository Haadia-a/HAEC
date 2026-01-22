import pytest

from haecxai.metrics.faithfulness import (
    compute_faithfulness,
    compute_faithfulness_correlation,
)

from haecxai.metrics.simplicity import compute_complexity


def _torch_or_skip():
    try:
        import torch
    except Exception as e:
        pytest.skip(f"torch not usable on this machine: {e}")
    return torch


def test_faithfulness_metrics_run():
    torch = _torch_or_skip()
    import torch.nn as nn

    class TinyBinaryNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(4, 1)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            x = self.conv(x)
            x = torch.relu(x)
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            x = self.sigmoid(x)
            return x

    torch.manual_seed(0)
    model = TinyBinaryNet().eval()

    inputs = torch.randn(4, 3, 8, 8)
    labels = torch.randint(0, 2, (4,))
    attributions = torch.randn_like(inputs)

    corr = compute_faithfulness_correlation(
        model=model,
        inputs=inputs,
        targets=labels,
        attributions=attributions,
        n_samples=3,
        subset_size=5,
    )

    faith = compute_faithfulness(
        model=model,
        inputs=inputs,
        targets=labels,
        attributions=attributions,
        k=5,
        xai="CRP",
    )

    comp = compute_complexity(attributions)

    assert isinstance(corr, float)
    assert isinstance(faith, float)
    assert isinstance(comp, float)
