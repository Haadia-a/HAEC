import pytest

from haecxai.metrics.simplicity import (
    compute_simplicity,
    compute_broadness,
    compute_fidelity,
    concept_quality,   # <- renamed evaluate_concept_quality → concept_quality
)


def _torch_or_skip():
    try:
        import torch
    except Exception as e:
        pytest.skip(f"torch not usable on this machine: {e}")
    return torch


def make_concept_toy(batch_size=10, num_concepts=5):
    torch = _torch_or_skip()
    torch.manual_seed(0)
    inputs = torch.randn(batch_size, 3, 8, 8)
    concept_acts = torch.rand(batch_size, num_concepts)
    labels = torch.randint(0, 2, (batch_size,))
    return inputs, concept_acts, labels


def test_concept_metrics_run():
    inputs, concept_acts, labels = make_concept_toy()

    simplicity = compute_simplicity(inputs, concept_acts, num_bins=5)
    broadness, activation_rates = compute_broadness(concept_acts, threshold=0.5)
    fidelity = compute_fidelity(concept_acts, labels, num_bins=5)

    assert isinstance(simplicity, float)
    assert isinstance(broadness, float)
    assert isinstance(fidelity, float)
    assert len(activation_rates) == concept_acts.shape[1]


def test_concept_quality_wrapper():
    inputs, concept_acts, labels = make_concept_toy()

    metrics = concept_quality(
        inputs=inputs,
        concept_activations=concept_acts,
        labels=labels,
        num_bins=5,
        threshold=0.5,
        verbose=False,
    )

    for key in ["simplicity", "broadness", "fidelity", "concept_activation_rates"]:
        assert key in metrics
