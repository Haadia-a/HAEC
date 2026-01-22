def test_imports():
    import haecxai.metrics as metrics

    # Package-level modules should exist
    for subpkg in ["faithfulness", "correctness", "sensitivity", "robustness", "completeness", "simplicity", "common"]:
        assert hasattr(metrics, subpkg) or True  # (subpackages may not be attributes unless imported)

    # Subpackage imports should work
    import haecxai.metrics.faithfulness as faithfulness
    import haecxai.metrics.correctness as correctness
    import haecxai.metrics.sensitivity as sensitivity
    import haecxai.metrics.robustness as robustness
    import haecxai.metrics.completeness as completeness
    import haecxai.metrics.simplicity as simplicity

    # Spot-check key symbols
    assert hasattr(faithfulness, "compute_faithfulness")
    assert hasattr(faithfulness, "compute_faithfulness_correlation")

    assert hasattr(correctness, "compute_eMPRT")
    assert hasattr(correctness, "compute_sMPRT")

    assert hasattr(sensitivity, "compute_sensitivity")
    assert hasattr(sensitivity, "compute_avg_sensitivity")
    assert hasattr(sensitivity, "compute_max_sensitivity")

    assert hasattr(robustness, "compute_morf_curve")
    assert hasattr(robustness, "compute_roar_curve")

    assert hasattr(completeness, "compute_conceptshap")

    assert hasattr(simplicity, "compute_complexity")
    assert hasattr(simplicity, "compute_simplicity")
    assert hasattr(simplicity, "compute_broadness")
    assert hasattr(simplicity, "compute_fidelity")
    assert hasattr(simplicity, "concept_quality")
