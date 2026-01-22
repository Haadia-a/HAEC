
def compute_completeness_score(original_acc: float, concept_acc: float, random_baseline: float = 0.5) -> float:
    """
    Completeness:
      (A_concept - A_rand) / (A_orig - A_rand), clipped to [0,1].
    """
    if original_acc <= random_baseline:
        return 0.0

    num = concept_acc - random_baseline
    den = original_acc - random_baseline
    if den <= 0:
        return 0.0

    return float(max(0.0, min(1.0, num / den)))
