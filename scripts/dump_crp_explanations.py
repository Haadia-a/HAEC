# import json
# from PIL import Image
# from tqdm import tqdm
# from pathlib import Path

# import torch
# from torchvision import transforms

# # Add the project root to path to import project modules
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from haecxai.modelhelpers.helper import VGG16_BinaryClassifier

# # CRP imports
# from crp.attribution import CondAttribution
# from crp.concepts import ChannelConcept
# from crp.helper import get_layer_names
# from zennit.canonizers import SequentialMergeBatchNorm
# from zennit.composites import EpsilonPlusFlat


# def main():
#     """
#     Dump CRP explanations for a batch of images.
#     This script loads images, generates CRP explanations, and saves them to disk.
#     """
#     print("=== CRP Heatmap Dump ===")

#     # Setup paths
#     data_dir = Path("data/raw/test/imgs")
#     results_dir = Path("results")
#     results_dir.mkdir(exist_ok=True)

#     # Device configuration
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # Load model
#     print("Loading model...")
#     model = VGG16_BinaryClassifier(pretrained=False)
#     model_path = "models/good_vgg16_512_inria_7_finetuned_epoch_3.pth"
#     # Fix: use weights_only=True for model weights to avoid FutureWarning
#     model.load_state_dict(
#         torch.load(model_path, map_location=device, weights_only=True)
#     )
#     model.to(device)
#     model.eval()

#     # Setup CRP
#     cc = ChannelConcept()
#     composite = EpsilonPlusFlat([SequentialMergeBatchNorm()])
#     attribution = CondAttribution(model, no_param_grad=True)

#     transform = transforms.Compose(
#         [
#             transforms.Resize((512, 512)),
#             transforms.ToTensor(),
#             transforms.Normalize(
#                 mean=[0.4045, 0.4143, 0.4043], std=[0.2852, 0.2935, 0.2993]
#             ),
#         ]
#     )

#     # Load images
#     print("Loading images...")
#     images = []
#     img_paths = []
#     max_samples = 20  # Limit to a reasonable number for evaluation
#     data_dir = Path("data/raw/test/imgs")

#     # Get all image files
#     img_files = []
#     for ext in ["*.jpg", "*.jpeg", "*.png"]:
#         img_files.extend(list(data_dir.glob(ext)))

#     # Limit the number of images
#     img_files = img_files[:max_samples]

#     if not img_files:
#         print(f"No image files found in {data_dir}. Please check the path.")
#         return

#     # Process images
#     images = []
#     labels = []
#     img_paths = []

#     for img_path in img_files:
#         try:
#             # Process image
#             img = Image.open(img_path).convert("RGB")
#             img_tensor = transform(img).unsqueeze(0)
#             images.append(img_tensor)
#             img_paths.append(img_path)

#             # Find corresponding annotation file
#             annot_path = data_dir.parent / "annots" / (img_path.stem + ".json")

#             # Default label is 0 (no person)
#             label = 0

#             # Check if annotation file exists
#             if annot_path.exists():
#                 try:
#                     with open(annot_path, "r") as f:
#                         annotation_data = json.load(f)

#                     # Check if any objects in the annotations have class "person"
#                     if "annotations" in annotation_data:
#                         for annotation in annotation_data["annotations"]:
#                             if annotation.get("class") == "person":
#                                 label = 1
#                                 break
#                 except Exception as e:
#                     print(f"Error reading annotation {annot_path}: {e}")

#             labels.append(label)

#         except Exception as e:
#             print(f"Error processing {img_path}: {e}")

#     # Stack images to create a batch
#     if not images:
#         print("No valid images found.")
#         return

#     inputs_batch = torch.cat(images, dim=0).to(device)
#     labels_tensor = torch.tensor(labels, dtype=torch.long).to(device)
#     print(f"Loaded {inputs_batch.size(0)} images.")
#     print(f"Found {labels_tensor.sum().item()} images with 'person' annotations.")

#     # Compute CRP explanations
#     print("Computing explanations...")
#     heatmaps = []

#     for i in range(inputs_batch.size(0)):
#         input_img = inputs_batch[i : i + 1].clone().detach()
#         input_img.requires_grad = True

#         # Use class 0 for all explanations for consistency
#         target_class = 0
#         conditions = [{"y": [target_class]}]

#         # Generate heatmap
#         try:
#             heatmap, _, _, _ = attribution(input_img, conditions, composite)

#             # Mean pool to score concepts
#             concept_importance = torch.mean(heatmap, dim=2)  # [1, num_concepts]
#             # Select Top-5 concepts
#             _, top5_indices = torch.topk(concept_importance[0], 5)

#             # Mask only Top-5 concepts
#             masked_heatmap = torch.zeros_like(heatmap)  # same shape
#             masked_heatmap[:, top5_indices, :] = heatmap[:, top5_indices, :]
#             # Save only top-5 concepts' activations
#             heatmaps.append(masked_heatmap)

#         except Exception as e:
#             print(f"Error generating explanation for image {i}: {e}")

#     if not heatmaps:
#         print("Failed to generate any explanations.")
#         return

#     heatmaps_batch = torch.cat(heatmaps, dim=0)

#     # Make sure the results directory exists
#     results_dir.mkdir(exist_ok=True)

#     # Save tensors
#     print("Saving tensors...")
#     torch.save(inputs_batch, results_dir / "inputs.pt")
#     torch.save(heatmaps_batch, results_dir / "heatmaps.pt")
#     torch.save(labels_tensor, results_dir / "labels.pt")

#     print(f"Done. Saved {inputs_batch.size(0)} samples to {results_dir}")
#     print(f"  - inputs.pt: {tuple(inputs_batch.shape)}")
#     print(f"  - heatmaps.pt: {tuple(heatmaps_batch.shape)}")
#     print(f"  - labels.pt: {tuple(labels_tensor.shape)}")


# if __name__ == "__main__":
#     main()


"""
dump_crp_explanations.py

Generate CRP (Conditional Relevance Propagation) heatmaps for a set of images,
and save:
  - inputs tensor
  - labels tensor
  - heatmaps tensor

This script is designed to be easy to read and modify:
- One job per function
- Clear inputs/outputs
- Minimal hidden state
"""
"""scripts/dump_crp_explanations.py

CLI utility to generate CRP explanations (heatmaps) for a dataset and store them on disk.

Key design goals:
- Safe to import (and safe to run `--help`) even if heavy deps like PyTorch are missing/broken.
- Lazy imports for torch/CRP-related libraries so import-time doesn’t crash.
- Clear, well-documented functions (each function has a short “what it does” comment).
"""
"""
scripts/dump_crp_explanations.py

Generate and save CRP explanation heatmaps for a dataset.

Design goals:
- Safe to import / safe to run `--help` even if PyTorch is broken.
- Lazy imports for torch and CRP-related libraries.
- Clear structure with a short comment before each function.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any, Tuple


# What it does: Import torch only when needed (after CLI parsing / at runtime).
def ensure_torch():
    """Return torch (and nn). Raise SystemExit with a helpful message if torch fails to import."""
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
    except Exception as e:
        raise SystemExit(
            "PyTorch failed to import (DLL load error). This script delays torch imports, "
            "but your environment still cannot load torch.\n\n"
            "Windows fixes that commonly resolve WinError 1114 / c10.dll:\n"
            "  1) Install Microsoft Visual C++ Redistributable 2015-2022 (x64)\n"
            "  2) Recreate venv and reinstall torch from pytorch.org (CPU wheel)\n"
            "  3) Ensure Python is 64-bit and matches the wheel\n\n"
            f"Original error: {type(e).__name__}: {e}"
        )
    return torch, nn


# What it does: Set deterministic seeds for reproducibility (torch only).
def set_seed(seed: int) -> None:
    """Set PYTHONHASHSEED and torch seeds."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch, _ = ensure_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# What it does: Load (inputs, labels) from a torch-saved .pt file containing a dict.
def load_inputs_and_labels(path: Path):
    """Load {'inputs': ..., 'labels': ...} from a .pt file."""
    torch, _ = ensure_torch()
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "inputs" in obj and "labels" in obj:
        return obj["inputs"], obj["labels"]
    raise ValueError(f"Expected dict with keys 'inputs' and 'labels' in {path}.")


# What it does: Build a tiny fallback model (works for smoke tests).
def build_tiny_cnn(num_classes: int = 10):
    """Create a small CNN model used as a fallback if no checkpoint is provided."""
    _, nn = ensure_torch()
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(8, num_classes),
    )
    return model.eval()


# What it does: Load a model from checkpoint or fall back to a tiny CNN.
def load_model(checkpoint_path: Path, num_classes: int):
    """Load model from checkpoint, supporting full model or state_dict, else fallback."""
    torch, _ = ensure_torch()

    if checkpoint_path is None:
        return build_tiny_cnn(num_classes=num_classes)

    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # If checkpoint is a full model object.
    if hasattr(ckpt, "eval") and callable(getattr(ckpt, "eval")):
        return ckpt.eval()

    # If checkpoint is state_dict-like.
    model = build_tiny_cnn(num_classes=num_classes)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict", ckpt)
        model.load_state_dict(sd, strict=False)
        return model.eval()

    raise ValueError(f"Unsupported checkpoint format: {type(ckpt)}")


# What it does: Compute CRP heatmaps for inputs for a fixed target class.
def compute_crp_heatmaps(model, inputs, target_class: int):
    """Compute CRP heatmaps. Imports CRP/Zennit lazily to avoid import-time crashes."""
    torch, _ = ensure_torch()

    try:
        from crp.attribution import CondAttribution  # type: ignore
        from crp.concepts import ChannelConcept  # type: ignore
        from zennit.composites import EpsilonPlusFlat  # type: ignore
    except Exception as e:
        raise SystemExit(
            "CRP/Zennit not available. Install the dependencies required for CRP.\n"
            f"Original error: {type(e).__name__}: {e}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    inputs = inputs.to(device)

    attribution = CondAttribution(model)
    composite = EpsilonPlusFlat()
    concept = ChannelConcept()

    heatmaps = []
    for i in range(inputs.size(0)):
        x_i = inputs[i : i + 1]
        conditions = [{"y": [int(target_class)]}]
        hm, _, _, _ = attribution(x_i, conditions, composite, concept=concept)
        heatmaps.append(hm.detach().cpu())

    heatmaps_batch = torch.cat(heatmaps, dim=0)

    # Ensure [B, C, H, W]
    if heatmaps_batch.dim() == 3:
        heatmaps_batch = heatmaps_batch.unsqueeze(1)

    return heatmaps_batch


# What it does: Save tensors + manifest to a folder.
def save_outputs(results_dir: Path, inputs, labels, heatmaps) -> None:
    """Write inputs.pt, labels.pt, heatmaps.pt, and manifest.json."""
    torch, _ = ensure_torch()
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.save(inputs.cpu(), results_dir / "inputs.pt")
    torch.save(labels.cpu(), results_dir / "labels.pt")
    torch.save(heatmaps.cpu(), results_dir / "heatmaps.pt")

    manifest: Dict[str, Any] = {
        "inputs_shape": list(getattr(inputs, "shape", ())),
        "labels_shape": list(getattr(labels, "shape", ())),
        "heatmaps_shape": list(getattr(heatmaps, "shape", ())),
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# What it does: Build the CLI parser.
def build_parser() -> argparse.ArgumentParser:
    """Create argparse parser for CRP dumping."""
    p = argparse.ArgumentParser(
        description="Generate and save CRP explanation heatmaps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset_pt", required=True, help="Path to .pt dict containing {'inputs','labels'}.")
    p.add_argument("--checkpoint", default=None, help="Optional model checkpoint (.pt).")
    p.add_argument("--results_dir", required=True, help="Output directory.")
    p.add_argument("--target_class", type=int, default=0, help="Target class index for CRP condition.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    return p


# What it does: Main CLI entrypoint (parse args then do heavy work).
def main(argv=None) -> None:
    """Parse arguments, compute CRP heatmaps, and save outputs."""
    args = build_parser().parse_args(argv)

    set_seed(args.seed)

    dataset_path = Path(args.dataset_pt)
    results_dir = Path(args.results_dir)
    checkpoint = Path(args.checkpoint) if args.checkpoint else None

    print("[1/4] Loading dataset...")
    inputs, labels = load_inputs_and_labels(dataset_path)

    num_classes = int(labels.max().item()) + 1 if hasattr(labels, "max") else 10

    print("[2/4] Loading model...")
    model = load_model(checkpoint, num_classes=num_classes)

    print("[3/4] Computing CRP heatmaps...")
    heatmaps = compute_crp_heatmaps(model, inputs, target_class=args.target_class)

    print("[4/4] Saving outputs...")
    save_outputs(results_dir, inputs, labels, heatmaps)
    print(f"Saved to: {results_dir.resolve()}")


if __name__ == "__main__":
    main()
