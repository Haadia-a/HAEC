import pytest

from haecxai.metrics.sensitivity import (
    compute_sensitivity,
    compute_avg_sensitivity,
    compute_max_sensitivity,
)


def _torch_or_skip():
    try:
        import torch
    except Exception as e:
        pytest.skip(f"torch not usable on this machine: {e}")
    return torch


def test_sensitivity_metrics_basic_invariants():
    torch = _torch_or_skip()
    torch.manual_seed(0)

    attributions = torch.rand(6, 1, 8, 8)
    perturbed = attributions + 0.01 * torch.randn_like(attributions)

    s_pair = compute_sensitivity(attributions, perturbed)
    assert isinstance(s_pair, float)
    assert s_pair >= 0.0

    perturbed_list = [attributions + 0.01 * torch.randn_like(attributions) for _ in range(5)]

    # Your function supports both call styles; this one is the cleanest:
    s_avg = compute_avg_sensitivity(attributions, perturbed_list)
    s_max = compute_max_sensitivity([attributions] + perturbed_list)

    assert isinstance(s_avg, float)
    assert isinstance(s_max, float)
    assert s_avg >= 0.0
    assert s_max >= 0.0
    assert s_max >= s_avg
