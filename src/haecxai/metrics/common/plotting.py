from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

def visualize_explanation_comparison(
    original_img,
    original_expl,
    random_expl,
    output_path: Union[str, Path] = None,
    title: str = "Explanation Comparison",
):
    """
    Utility for: sMPRT, eMPRT (visual inspection)

    Plot original image, original explanation, and randomized-model explanation.
    """
    import torch

    if isinstance(original_img, torch.Tensor):
        original_img = original_img.cpu().numpy()
    if isinstance(original_expl, torch.Tensor):
        original_expl = original_expl.cpu().numpy()
    if isinstance(random_expl, torch.Tensor):
        random_expl = random_expl.cpu().numpy()

    # [C,H,W] -> [H,W,C] for RGB
    if original_img.ndim == 3 and original_img.shape[0] == 3:
        original_img = np.transpose(original_img, (1, 2, 0))
        if original_img.max() <= 1.0 and original_img.min() < 0:
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            original_img = np.clip(original_img * std + mean, 0, 1)

    def to_gray(expl):
        if expl.ndim == 3 and expl.shape[0] in [1, 3]:
            if expl.shape[0] == 3:
                expl = np.mean(np.transpose(expl, (1, 2, 0)), axis=2)
            else:
                expl = expl[0]
        return expl

    original_expl = to_gray(original_expl)
    random_expl = to_gray(random_expl)

    fig = plt.figure(figsize=(15, 5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1])

    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(original_img)
    ax0.set_title("Original Image")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[1])
    im1 = ax1.imshow(original_expl, cmap="viridis")
    ax1.set_title("Original Model Explanation")
    ax1.axis("off")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(gs[2])
    im2 = ax2.imshow(random_expl, cmap="viridis")
    ax2.set_title("Randomized Model Explanation")
    ax2.axis("off")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=200, bbox_inches="tight")

    return fig


def visualize_removal_curves(
    morf_accuracies: Dict[float, float],
    roar_accuracies: Dict[float, float] | None = None,
    random_accuracies: Dict[float, float] | None = None,
    output_path: Union[str, Path] | None = None,
    title: str | None = None,
):
    """
    Utility for: MoRF, ROAR

    Plot accuracy vs fraction removed for MoRF/ROAR/random.
    """
    morf_points = sorted(morf_accuracies.items())
    morf_x, morf_y = zip(*morf_points)

    plt.figure(figsize=(10, 6))
    plt.plot(morf_x, morf_y, "o-", label="MoRF (Most Relevant First)")

    if roar_accuracies:
        roar_points = sorted(roar_accuracies.items())
        roar_x, roar_y = zip(*roar_points)
        plt.plot(roar_x, roar_y, "s-", label="ROAR (Remove And Retrain)")

    if random_accuracies:
        random_points = sorted(random_accuracies.items())
        random_x, random_y = zip(*random_points)
        plt.plot(random_x, random_y, "^--", label="Random Removal")

    plt.xlabel("Fraction of Features Removed")
    plt.ylabel("Accuracy (%)")
    plt.title(title if title else "Feature Removal Impact on Model Performance")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.xticks([x for x in morf_x], [f"{int(x * 100)}%" for x in morf_x])

    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=200, bbox_inches="tight")

    return plt.gcf()
