import pytest

from haecxai.metrics.completeness import compute_conceptshap


def _torch_or_skip():
    try:
        import torch
    except Exception as e:
        pytest.skip(f"torch not usable on this machine: {e}")
    return torch


def test_conceptshap_runs_and_returns_expected_shape():
    torch = _torch_or_skip()
    import torch.nn as nn

    torch.manual_seed(0)

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, 2),
    )
    model.eval()

    inputs = torch.randn(4, 3, 8, 8)
    targets = torch.tensor([0, 1, 0, 1])

    num_concepts = 5
    concept_acts = torch.rand(inputs.size(0), num_concepts)

    # Your implementation seems positional, not keyword-based.
    out = compute_conceptshap(model, inputs, targets, concept_acts)

    # Accept either tensor/ndarray or dict output
    if isinstance(out, dict):
        assert len(out) > 0
    else:
        # either (num_concepts,) or (batch,num_concepts) is okay
        assert hasattr(out, "shape")
        assert out.shape[-1] == num_concepts
