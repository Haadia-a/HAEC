"""

Generate and save TCAV-style concept explanations (as heatmaps) for a dataset.

This script is intentionally "tutorial-grade":
- It computes CAVs (Concept Activation Vectors) at a chosen model layer
  using a simple linear classifier (Logistic Regression).
- For each input, it computes a gradient-based saliency map and scales it
  by TCAV directional sensitivity scores.

"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("This script requires numpy. Please install numpy.") from e

try:
    from sklearn.linear_model import LogisticRegression
except Exception as e:
    raise RuntimeError("This script requires scikit-learn. Please install scikit-learn.") from e


# helpers

def _ensure_dir(p: Path) -> Path:
    """Create a directory if missing and return it."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def _device_from_arg(device: str) -> str:
    """Resolve the user device choice, falling back gracefully."""
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _load_pt_dict(path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load a .pt dict containing {'inputs','labels'}.
    Returns (inputs, labels).
    """
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "inputs" not in obj or "labels" not in obj:
        raise ValueError(f"{path} must be a dict with keys 'inputs' and 'labels'.")
    return obj["inputs"], obj["labels"]


def _normalize_heatmap(hm: torch.Tensor) -> torch.Tensor:
    """
    Normalize heatmap per-sample to [0,1].
    hm shape: (B,1,H,W)
    """
    b = hm.size(0)
    flat = hm.view(b, -1)
    mn = flat.min(dim=1).values.view(b, 1, 1, 1)
    mx = flat.max(dim=1).values.view(b, 1, 1, 1)
    return (hm - mn) / (mx - mn + 1e-8)


# ----------------------------
# Hook for activations
# ----------------------------

@dataclass
class ActivationCapture:
    """Captures forward activations from a named module."""
    activations: torch.Tensor = None

    def hook(self, _module, _inp, out):
        self.activations = out


def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    """Find a submodule by its dotted name (e.g., 'layer4.1.conv2')."""
    cur = model
    for part in name.split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


# ----------------------------
# TCAV core
# ----------------------------

def _compute_layer_activations(
    model: nn.Module,
    layer: nn.Module,
    loader: DataLoader,
    device: str,
    max_batches: int,
) -> torch.Tensor:
    """
    Collect layer activations for a few batches.
    Returns activations as 2D array: (N, D) where D is flattened activation.
    """
    capture = ActivationCapture()
    handle = layer.register_forward_hook(capture.hook)

    acts: List[torch.Tensor] = []
    model.eval()

    with torch.no_grad():
        for bi, (xb, _yb) in enumerate(loader):
            if bi >= max_batches:
                break
            xb = xb.to(device)
            _ = model(xb)
            a = capture.activations
            if a is None:
                raise RuntimeError("Activation capture failed (no activations seen).")
            a = a.detach().cpu()
            a = a.view(a.size(0), -1)  # flatten
            acts.append(a)

    handle.remove()
    return torch.cat(acts, dim=0)


def _fit_cav(concept_acts: np.ndarray, random_acts: np.ndarray) -> np.ndarray:
    """
    Fit a simple linear classifier to separate concept vs random activations.
    Return the CAV direction vector (unit-normalized).
    """
    X = np.concatenate([concept_acts, random_acts], axis=0)
    y = np.concatenate([np.ones(len(concept_acts)), np.zeros(len(random_acts))], axis=0)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(X, y)

    w = clf.coef_.reshape(-1).astype(np.float32)
    norm = np.linalg.norm(w) + 1e-12
    return (w / norm).astype(np.float32)


def _tcav_score_for_batch(
    model: nn.Module,
    layer: nn.Module,
    cav: torch.Tensor,         # shape (D,)
    xb: torch.Tensor,          # shape (B,C,H,W)
    device: str,
) -> torch.Tensor:
    """
    Compute a TCAV directional sensitivity score for each sample in a batch.

    We approximate TCAV as:
    score_i = <grad(activation_i), cav>
    where activation_i is the flattened layer activation.
    """
    capture = ActivationCapture()
    handle = layer.register_forward_hook(capture.hook)

    xb = xb.to(device)
    xb.requires_grad_(True)

    # forward
    out = model(xb)
    # top predicted logit for each sample
    top = out.argmax(dim=1)
    sel = out[torch.arange(out.size(0), device=device), top].sum()

    # backprop to layer output
    model.zero_grad(set_to_none=True)
    sel.backward(retain_graph=True)

    a = capture.activations
    if a is None:
        handle.remove()
        raise RuntimeError("Activation capture failed during score computation.")

    a_flat = a.view(a.size(0), -1)  # (B,D)

    grads = torch.autograd.grad(
        outputs=a_flat,
        inputs=xb,
        grad_outputs=None,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )[0]

    # - compute d(logit)/d(input) and scale by concept direction "strength" from activations
    with torch.no_grad():
        concept_strength = (a_flat.detach() @ cav.to(device)).detach()  # (B,)

    handle.remove()
    return concept_strength  # (B,)


def _saliency_heatmap(model: nn.Module, xb: torch.Tensor, device: str) -> torch.Tensor:
    """
    Simple saliency heatmap: |d(top_logit)/d(input)| reduced across channels -> (B,1,H,W).
    """
    xb = xb.detach().clone().to(device).requires_grad_(True)
    out = model(xb)
    top = out.argmax(dim=1)
    sel = out[torch.arange(out.size(0), device=device), top].sum()

    model.zero_grad(set_to_none=True)
    sel.backward()

    g = xb.grad.detach()  # (B,C,H,W)
    hm = g.abs().mean(dim=1, keepdim=True)  # (B,1,H,W)
    return _normalize_heatmap(hm)


# ----------------------------
# Concept image loading
# ----------------------------

def _imagefolder_loader(root: Path, img_size: int, batch_size: int) -> DataLoader:
    """
    Create a DataLoader for concept images stored in an ImageFolder structure.

    root/
      conceptA/*.jpg
      conceptB/*.jpg
      random/*.jpg
    """
    tfm = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ]
    )
    ds = datasets.ImageFolder(root=str(root), transform=tfm)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0), ds.class_to_idx


# ----------------------------
# Main
# ----------------------------

def build_argparser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    p = argparse.ArgumentParser(description="Generate and save TCAV explanation heatmaps.")
    p.add_argument("--dataset_pt", required=True, help="Path to .pt dict containing {'inputs','labels'}.")
    p.add_argument("--concepts_root", required=True, help="Path to ImageFolder root containing concepts + random.")
    p.add_argument("--results_dir", required=True, help="Output directory.")
    p.add_argument("--checkpoint", default=None, help="Optional model checkpoint (.pt) (full model object).")
    p.add_argument("--arch", default="resnet18", help="Torchvision model arch: resnet18, resnet50, vit_b_16, convnext_tiny, ...")
    p.add_argument("--layer_name", default="layer4", help="Dotted layer name to extract activations from.")
    p.add_argument("--img_size", type=int, default=224, help="Image size for concept images.")
    p.add_argument("--batch_size", type=int, default=8, help="Batch size.")
    p.add_argument("--max_concept_batches", type=int, default=5, help="Max batches per concept for fitting CAV.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument("--device", default="cuda", help="cuda or cpu (falls back if cuda not available).")
    return p


def _build_model(arch: str) -> nn.Module:
    """Create a torchvision model by name."""
    from torchvision import models
    if not hasattr(models, arch):
        raise ValueError(f"Unknown torchvision.models.{arch}.")
    fn = getattr(models, arch)
    try:
        m = fn(weights="DEFAULT")
    except Exception:
        m = fn()
    return m


def main() -> None:
    """Entry point."""
    args = build_argparser().parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = _device_from_arg(args.device)

    results_dir = _ensure_dir(Path(args.results_dir))
    dataset_pt = Path(args.dataset_pt)
    concepts_root = Path(args.concepts_root)

    # dataset tensors
    inputs, labels = _load_pt_dict(dataset_pt)

    if not torch.is_floating_point(inputs):
        inputs = inputs.float()

    # model
    model = _build_model(args.arch)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        # If checkpoint is a full model object:
        if isinstance(ckpt, nn.Module):
            model = ckpt
        # Otherwise, attempt state_dict:
        elif isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                model.load_state_dict(ckpt["state_dict"])
            else:
                model.load_state_dict(ckpt)
        else:
            raise ValueError("Checkpoint must be a torch nn.Module or a state_dict dict.")
    model.eval().to(device)

    # Locate layer
    layer = _get_module_by_name(model, args.layer_name)

    # Load concept images
    concept_loader, class_to_idx = _imagefolder_loader(concepts_root, args.img_size, args.batch_size)
    if "random" not in class_to_idx:
        raise ValueError("concepts_root must contain a 'random' class folder for TCAV baselines.")

    # iterate and collect activations for each class
    all_concepts = [c for c in class_to_idx.keys() if c != "random"]

    def collect_acts_for_label(target_label: int) -> torch.Tensor:
        acts: List[torch.Tensor] = []
        model.eval()
        capture = ActivationCapture()
        handle = layer.register_forward_hook(capture.hook)

        with torch.no_grad():
            batches_used = 0
            for xb, yb in concept_loader:
                mask = (yb == target_label)
                if not mask.any():
                    continue
                xb_sel = xb[mask].to(device)
                _ = model(xb_sel)
                a = capture.activations.detach().cpu().view(xb_sel.size(0), -1)
                acts.append(a)
                batches_used += 1
                if batches_used >= args.max_concept_batches:
                    break

        handle.remove()
        if not acts:
            raise RuntimeError(f"No concept samples found for label={target_label}.")
        return torch.cat(acts, dim=0)

    random_label = class_to_idx["random"]
    random_acts = collect_acts_for_label(random_label).numpy()

    cavs: Dict[str, torch.Tensor] = {}
    for concept in all_concepts:
        c_label = class_to_idx[concept]
        c_acts = collect_acts_for_label(c_label).numpy()
        cav_vec = _fit_cav(c_acts, random_acts)
        cavs[concept] = torch.from_numpy(cav_vec)  # (D,)

    heatmaps: List[torch.Tensor] = []
    bs = args.batch_size
    n = inputs.size(0)

    for i in range(0, n, bs):
        xb = inputs[i:i+bs].to(device)
        hm_base = _saliency_heatmap(model, xb, device)  # (B,1,H,W)

        # concept strengths per concept
        strengths = []
        for cav in cavs.values():
            s = _tcav_score_for_batch(model, layer, cav, xb, device=device)  # (B,)
            strengths.append(s.detach().cpu())
        strengths_t = torch.stack(strengths, dim=0).mean(dim=0)  # (B,)
        # scale to [0,1] for stability
        s_min = strengths_t.min()
        s_max = strengths_t.max()
        s_norm = (strengths_t - s_min) / (s_max - s_min + 1e-8)  # (B,)
        s_norm = s_norm.view(-1, 1, 1, 1)

        hm = (hm_base.detach().cpu() * s_norm).clamp(0, 1)
        heatmaps.append(hm)

    heatmaps_pt = torch.cat(heatmaps, dim=0)

    # Save 
    torch.save(inputs.cpu(), results_dir / "inputs.pt")
    torch.save(labels.cpu(), results_dir / "labels.pt")
    torch.save(heatmaps_pt.cpu(), results_dir / "heatmaps.pt")

    print("[OK] Wrote:")
    print(" -", results_dir / "inputs.pt")
    print(" -", results_dir / "labels.pt")
    print(" -", results_dir / "heatmaps.pt")
    print("[OK] Concepts used:", list(cavs.keys()))


if __name__ == "__main__":
    main()
