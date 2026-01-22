# import argparse
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset

# from haecxai.modelhelpers.helper import VGG16_BinaryClassifier
# from haecxai.metrics.metrics import (
#     compute_sMPRT,
#     compute_eMPRT,
#     compute_faithfulness_correlation,
#     compute_faithfulness,
#     compute_complexity,
#     compute_max_sensitivity,
#     compute_avg_sensitivity,
#     compute_morf_curve,
#     compute_roar_curve,
#     visualize_explanation_comparison,
#     visualize_removal_curves,
#     compute_road,
#     compute_simplicity,
#     compute_broadness,
#     compute_fidelity,
#     compute_completeness_score,
#     compute_conceptshap,
# )
# from scripts.dump_craft_explanations import craft_explainer_fn

# # Import CRP and CRAFT explainers
# from zennit.composites import EpsilonPlusFlat
# from zennit.canonizers import SequentialMergeBatchNorm
# from crp.attribution import CondAttribution
# from crp.concepts import ChannelConcept

# def load_model():
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = VGG16_BinaryClassifier(pretrained=False)
#     model_path = "models/good_vgg16_512_inria_7_finetuned_epoch_3.pth"
#     model.load_state_dict(
#         torch.load(model_path, map_location=device, weights_only=True)
#     )
#     model.to(device)
#     model.eval()
#     return model

# def ensure_compatible_dimensions(inputs, heatmaps):
#     if heatmaps.shape != inputs.shape:
#         # If heatmaps are [B, 1, H, W] and inputs are [B, 3, H, W], repeat across channels
#         if len(heatmaps.shape) == 4 and heatmaps.shape[1] == 1 and inputs.shape[1] > 1:
#             num_channels = inputs.shape[1]
#             heatmaps = heatmaps.repeat(1, num_channels, 1, 1)
#         # If heatmaps are [B, H, W], expand and repeat
#         elif len(heatmaps.shape) == 3 and len(inputs.shape) == 4:
#             num_channels = inputs.shape[1]
#             heatmaps = heatmaps.unsqueeze(1).repeat(1, num_channels, 1, 1)
#     assert heatmaps.shape == inputs.shape, f"Heatmap shape {heatmaps.shape} must match input shape {inputs.shape}"
#     return heatmaps

# def create_dummy_explainer_fn(heatmaps):
#     def dummy_explainer(model, inputs):
#         batch_size = inputs.size(0)
#         if batch_size == heatmaps.size(0):
#             return heatmaps
#         else:
#             return heatmaps[:batch_size]
#     return dummy_explainer

# def crp_explainer_fn(model, inputs):
#     inputs_prepared = inputs.clone().detach().requires_grad_()
#     cc = ChannelConcept()
#     composite = EpsilonPlusFlat([SequentialMergeBatchNorm()])
#     attribution = CondAttribution(model, no_param_grad=True)
#     batch_size = inputs_prepared.size(0)
#     heatmaps = []
#     for i in range(batch_size):
#         input_img = inputs_prepared[i : i + 1]
#         target_class = 0
#         conditions = [{"y": [target_class]}]
#         heatmap, _, _, _ = attribution(input_img, conditions, composite)
#         heatmaps.append(heatmap)
#     heatmaps_batch = torch.cat(heatmaps, dim=0)
#     if len(heatmaps_batch.shape) == 3 and len(inputs.shape) == 4:
#         num_channels = inputs.shape[1]
#         heatmaps_batch = heatmaps_batch.unsqueeze(1).repeat(1, num_channels, 1, 1)
#     return heatmaps_batch

# def generate_perturbed_inputs(inputs, n_samples=5, noise_std=0.05):
#     perturbed_inputs = [inputs]
#     for i in range(n_samples):
#         noise = noise_std * torch.randn_like(inputs)
#         perturbed = inputs + noise
#         perturbed_inputs.append(perturbed)
#     return perturbed_inputs

# def compute_sensitivity_metrics(model, inputs, dummy_explainer_fn, n_samples=5, noise_std=0.05):
#     perturbed_inputs = generate_perturbed_inputs(inputs, n_samples, noise_std)
#     attributions_list = []
#     for p_inputs in perturbed_inputs:
#         p_inputs_prepared = p_inputs.clone().detach()
#         p_inputs_prepared.requires_grad = True
#         attributions = dummy_explainer_fn(model, p_inputs_prepared)
#         attributions_list.append(attributions)
#     max_sensitivity = compute_max_sensitivity(attributions_list)
#     avg_sensitivity = compute_avg_sensitivity(attributions_list)
#     return max_sensitivity, avg_sensitivity

# def create_data_loader_for_roar(inputs, labels, batch_size=8):
#     dataset = TensorDataset(inputs, labels)
#     loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
#     return loader

# def main():
#     parser = argparse.ArgumentParser(description="Evaluate CRP or CRAFT explanations.")
#     parser.add_argument("--method", choices=["crp", "craft"], required=True, help="Explanation method to evaluate.")
#     parser.add_argument("--save-heatmaps", action="store_true", help="Regenerate and save heatmaps for the selected method.")
#     args = parser.parse_args()

#     method = args.method.lower()
#     is_crp = method == "crp"
#     is_craft = method == "craft"

#     # Set up filenames and explainer
#     results_dir = Path("results")
#     figures_dir = results_dir / "figures"
#     roar_models_dir = results_dir / f"roar_models_{method}"
#     metrics_file = results_dir / f"{method}_evaluation_metrics.csv"
#     heatmaps_file = results_dir / ("heatmaps.pt" if is_crp else "heatmaps_craft.pt")
#     inputs_file = results_dir / ("inputs.pt" if is_crp else "inputs_craft.pt")
#     labels_file = results_dir / ("labels.pt" if is_crp else "labels_craft.pt")

#     # Ensure directories exist
#     results_dir.mkdir(exist_ok=True)
#     figures_dir.mkdir(exist_ok=True)
#     roar_models_dir.mkdir(exist_ok=True)

#     # Load model
#     print(f"Loading model for {method.upper()}...")
#     model = load_model()
#     device = next(model.parameters()).device

#     # Load tensors
#     print("Loading input tensors...")
#     if not inputs_file.exists():
#         # Fallback to CRP filenames for CRAFT if not present
#         if is_craft and (results_dir / "inputs.pt").exists():
#             inputs = torch.load(results_dir / "inputs.pt", weights_only=False)
#             labels = torch.load(results_dir / "labels.pt", weights_only=False)
#         else:
#             print(f"Error: {inputs_file} not found. Please generate inputs.")
#             return
#     else:
#         inputs = torch.load(inputs_file, weights_only=False)
#         labels = torch.load(labels_file, weights_only=False)

#     print(f"Loaded {inputs.size(0)} samples.")

#     # Load or generate heatmaps
#     if args.save_heatmaps or not heatmaps_file.exists():
#         print(f"Generating and saving heatmaps for {method.upper()}...")
#         if is_crp:
#             heatmaps = crp_explainer_fn(model, inputs)
#         else:
#             heatmaps = craft_explainer_fn(model, inputs)
#         torch.save(heatmaps, heatmaps_file)
#     else:
#         print(f"Loading precomputed heatmaps from {heatmaps_file}...")
#         heatmaps = torch.load(heatmaps_file, weights_only=False)

#     # Ensure heatmaps are compatible
#     heatmaps = ensure_compatible_dimensions(inputs, heatmaps)
#     dummy_explainer_fn = create_dummy_explainer_fn(heatmaps)
#     explainer_fn = crp_explainer_fn if is_crp else craft_explainer_fn

#     # Metrics dictionary
#     metrics = {}

#     # Faithfulness Metrics
#     print("\n# Faithfulness Metrics")
#     print("Computing faithfulness correlation...")
#     faith_corr = compute_faithfulness_correlation(
#         model=model,
#         inputs=inputs,
#         targets=labels,
#         attributions=heatmaps,
#         n_samples=10,
#         subset_size=5,
#     )
#     metrics["Faithfulness Corr"] = faith_corr
#     print(f"Faithfulness Correlation: {faith_corr:.4f}")

#     print("Computing faithfulness drop...")
#     k = int(0.1 * np.prod(inputs.shape[1:]))
#     faith_drop = compute_faithfulness(
#         model=model,
#         inputs=inputs,
#         targets=labels,
#         attributions=heatmaps,
#         k=k,
#     )
#     metrics["Faithfulness Drop"] = faith_drop
#     print(f"Faithfulness Drop: {faith_drop:.4f}")

#     # Complexity
#     print("\n# Complexity Metrics")
#     print("Computing complexity...")
#     complexity = compute_complexity(heatmaps)
#     metrics["Complexity"] = complexity
#     print(f"Complexity: {complexity:.4f}")

#     # Sensitivity
#     print("\n# Sensitivity Metrics")
#     print("Computing sensitivity metrics...")
#     def compute_dynamic_sensitivity_metrics(model, inputs, n_samples=5, noise_std=0.05):
#         perturbed_inputs = generate_perturbed_inputs(inputs, n_samples, noise_std)
#         attributions_list = []
#         for p_inputs in perturbed_inputs:
#             attributions = explainer_fn(model, p_inputs)
#             attributions_list.append(attributions)
#         max_sens = compute_max_sensitivity(attributions_list)
#         avg_sens = compute_avg_sensitivity(attributions_list)
#         return max_sens, avg_sens
#     max_sensitivity, avg_sensitivity = compute_dynamic_sensitivity_metrics(
#         model=model, inputs=inputs, n_samples=5, noise_std=0.05
#     )
#     metrics["Max Sensitivity"] = max_sensitivity
#     metrics["Avg Sensitivity"] = avg_sensitivity
#     print(f"Max Sensitivity: {max_sensitivity:.4f}")
#     print(f"Avg Sensitivity: {avg_sensitivity:.4f}")

#     # sMPRT / eMPRT
#     print("\n# sMPRT / eMPRT Metrics")
#     print("Computing sMPRT...")
#     smprt_score = compute_sMPRT(
#         model=model,
#         inputs=inputs,
#         explainer_fn=explainer_fn,
#         n_noise_samples=5,
#         noise_std=0.05,
#         similarity_metric="cosine",
#     )
#     metrics["sMPRT Score"] = smprt_score
#     print(f"sMPRT Score: {smprt_score:.4f}")
#     print("Computing eMPRT...")
#     emprt_score = compute_eMPRT(
#         model=model,
#         inputs=inputs,
#         explainer_fn=explainer_fn,
#         entropy_method="histogram",
#     )
#     metrics["eMPRT Score"] = emprt_score
#     print(f"eMPRT Score: {emprt_score:.4f}")

#     # MoRF
#     print("\n# MoRF Metrics")
#     print("Computing MoRF curve...")
#     morf_zero_curve = compute_morf_curve(
#         model=model,
#         inputs=inputs,
#         targets=labels,
#         explainer_fn=dummy_explainer_fn,
#         removal_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
#         masking_strategy="zero",
#     )
#     morf_mean_curve = compute_morf_curve(
#         model=model,
#         inputs=inputs,
#         targets=labels,
#         explainer_fn=dummy_explainer_fn,
#         removal_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
#         masking_strategy="mean",
#     )
#     baseline_acc = morf_zero_curve[0.0]
#     morf_zero_aoc = sum([
#         baseline_acc - acc for ratio, acc in morf_zero_curve.items() if ratio > 0
#     ]) / len([r for r in morf_zero_curve.keys() if r > 0])
#     morf_mean_aoc = sum([
#         baseline_acc - acc for ratio, acc in morf_mean_curve.items() if ratio > 0
#     ]) / len([r for r in morf_mean_curve.keys() if r > 0])
#     metrics["MoRF Zero AoC"] = morf_zero_aoc
#     metrics["MoRF Mean AoC"] = morf_mean_aoc
#     print(f"MoRF Zero Area over Curve: {morf_zero_aoc:.4f}")
#     print(f"MoRF Mean Area over Curve: {morf_mean_aoc:.4f}")
#     # Save MoRF curves
#     fig_zero = visualize_removal_curves(
#         morf_accuracies=morf_zero_curve,
#         output_path=figures_dir / f"{method}_morf_zero_curve.png",
#         title=f"{method.upper()} MoRF Curve with Zero Masking",
#     )
#     plt.close(fig_zero)
#     fig_mean = visualize_removal_curves(
#         morf_accuracies=morf_mean_curve,
#         output_path=figures_dir / f"{method}_morf_mean_curve.png",
#         title=f"{method.upper()} MoRF Curve with Mean Masking",
#     )
#     plt.close(fig_mean)

#     # ROAR
#     print("\n# ROAR Metrics")
#     num_samples = inputs.size(0)
#     num_train = int(0.8 * num_samples)
#     indices = torch.randperm(num_samples)
#     train_indices = indices[:num_train]
#     test_indices = indices[num_train:]
#     train_inputs = inputs[train_indices]
#     train_labels = labels[train_indices]
#     test_inputs = inputs[test_indices]
#     test_labels = labels[test_indices]
#     train_loader = create_data_loader_for_roar(train_inputs, train_labels, batch_size=8)
#     test_loader = create_data_loader_for_roar(test_inputs, test_labels, batch_size=8)
#     roar_curve = compute_roar_curve(
#         model=model,
#         train_loader=train_loader,
#         test_loader=test_loader,
#         explainer_fn=dummy_explainer_fn,
#         removal_ratios=[0.1, 0.3, 0.5],
#         masking_strategy="zero",
#         model_class=VGG16_BinaryClassifier,
#         epochs=3,
#         save_dir=str(roar_models_dir),
#     )
#     baseline_acc_roar = roar_curve[0.0]
#     roar_aoc = sum([
#         baseline_acc_roar - acc for ratio, acc in roar_curve.items() if ratio > 0
#     ]) / len([r for r in roar_curve.keys() if r > 0])
#     metrics["ROAR AoC"] = roar_aoc
#     print(f"ROAR Area over Curve: {roar_aoc:.4f}")
#     fig_roar = visualize_removal_curves(
#         morf_accuracies=morf_zero_curve,
#         roar_accuracies=roar_curve,
#         output_path=figures_dir / f"{method}_roar_curve.png",
#         title=f"{method.upper()} ROAR vs MoRF Comparison",
#     )
#     plt.close(fig_roar)

#     # Save metrics to CSV
#     print("\nSaving metrics to CSV...")
#     metrics_df = pd.DataFrame({"Metric": list(metrics.keys()), "Value": list(metrics.values())})
#     metrics_df.to_csv(metrics_file, index=False)
#     print(f"Metrics saved to {metrics_file}")

#     # Explanation comparison visualization
#     print("Creating explanation comparison visualization...")
#     from src.metrics import create_randomized_model
#     rand_model = create_randomized_model(model)
#     rand_model.to(device)
#     rand_model.eval()
#     sample_idx = 0
#     sample_input = inputs[sample_idx : sample_idx + 1]
#     orig_expl = explainer_fn(model, sample_input)[0]
#     rand_expl = explainer_fn(rand_model, sample_input)[0]
#     fig = visualize_explanation_comparison(
#         original_img=inputs[sample_idx],
#         original_expl=orig_expl,
#         random_expl=rand_expl,
#         output_path=figures_dir / f"{method}_explanation_comparison.png",
#         title=f"{method.upper()} Explanation Comparison\nsMPRT: {smprt_score:.3f}, eMPRT: {emprt_score:.3f}",
#     )
#     plt.close(fig)

#     # Completeness & ConceptSHAP
#     print("\n=== Running Completeness Score and ConceptSHAP evaluation ===")
#     concept_activations = torch.mean(heatmaps, dim=(2, 3))
#     num_concepts = concept_activations.shape[1]
#     print(f"Extracted {num_concepts} concepts from heatmaps")
#     with torch.no_grad():
#         inputs = inputs.to(next(model.parameters()).device)
#         original_outputs = model(inputs)
#         if original_outputs.shape[1] == 1:
#             original_preds = (original_outputs > 0.5).float().squeeze()
#         else:
#             _, original_preds = torch.max(original_outputs, 1)
#     class TinyMLP(nn.Module):
#         def __init__(self, input_size, hidden_size=16):
#             super(TinyMLP, self).__init__()
#             self.fc1 = nn.Linear(input_size, hidden_size)
#             self.relu = nn.ReLU()
#             self.fc2 = nn.Linear(hidden_size, 1)
#             self.sigmoid = nn.Sigmoid()
#         def forward(self, x):
#             x = self.fc1(x)
#             x = self.relu(x)
#             x = self.fc2(x)
#             x = self.sigmoid(x)
#             return x
#     device = next(model.parameters()).device
#     learning_rate = 0.001
#     num_epochs = 50
#     tiny_mlp = TinyMLP(input_size=num_concepts).to(device)
#     criterion = nn.BCELoss()
#     optimizer = optim.Adam(tiny_mlp.parameters(), lr=learning_rate)
#     concept_data = concept_activations.float()
#     target_data = labels.float().unsqueeze(1)
#     dataset = TensorDataset(concept_data, target_data)
#     data_loader = DataLoader(dataset, batch_size=8, shuffle=True)
#     tiny_mlp.train()
#     for epoch in range(num_epochs):
#         total_loss = 0
#         for concepts, targets in data_loader:
#             concepts, targets = concepts.to(device), targets.to(device)
#             outputs = tiny_mlp(concepts)
#             loss = criterion(outputs, targets)
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()
#         if (epoch + 1) % 10 == 0:
#             print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(data_loader):.4f}")
#     tiny_mlp.eval()
#     with torch.no_grad():
#         concept_outputs = tiny_mlp(concept_data.to(device))
#         concept_preds = (concept_outputs > 0.5).float().cpu().squeeze()
#         labels_cpu = labels.float().cpu()
#         concept_acc = torch.mean((concept_preds == labels_cpu).float()).item()
#         concept_outputs_for_shap = concept_outputs.detach().cpu().squeeze()
#     labels = labels.to(original_preds.device)
#     original_acc = torch.mean((original_preds == labels.float()).float()).item()
#     random_baseline = 0.5
#     completeness_score = compute_completeness_score(
#         original_acc=original_acc,
#         concept_acc=concept_acc,
#         random_baseline=random_baseline,
#     )
#     print(f"Original model accuracy: {original_acc:.4f}")
#     print(f"Tiny MLP concept model accuracy: {concept_acc:.4f}")
#     print(f"Completeness Score: {completeness_score:.4f}")
#     metrics["Completeness Score"] = completeness_score
#     print("Computing ConceptSHAP values...")
#     concept_shap_values = compute_conceptshap(
#         concept_activations=concept_activations,
#         predictions=concept_outputs_for_shap,
#         num_samples=50,
#     )
#     top_concepts = list(concept_shap_values.items())[:5]
#     print(f"Top {len(top_concepts)} concepts by ConceptSHAP value:")
#     for concept_idx, shap_value in top_concepts:
#         print(f"Concept {concept_idx}: {shap_value:.6f}")
#     avg_conceptshap = np.mean(list(concept_shap_values.values()))
#     print(f"Average ConceptSHAP: {avg_conceptshap:.6f}")
#     metrics["Avg ConceptSHAP"] = avg_conceptshap
#     plt.figure(figsize=(10, 6))
#     concept_indices = list(concept_shap_values.keys())
#     shap_values = list(concept_shap_values.values())
#     plt.bar(concept_indices[:10], shap_values[:10])
#     plt.title("Top 10 Concepts by ConceptSHAP Value")
#     plt.xlabel("Concept Index")
#     plt.ylabel("ConceptSHAP Value")
#     plt.tight_layout()
#     plt.savefig(figures_dir / f"{method}_conceptshap_values.png", dpi=200, bbox_inches="tight")
#     plt.close()
#     print("\n=== Running ROAD Evaluation ===")
#     road_results = compute_road(
#         concept_activations=concept_activations,
#         model=tiny_mlp,
#         labels=labels,
#         removal_fractions=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
#         random_seed=42,
#     )
#     baseline_acc_road = road_results[0.0]
#     avg_road_drop = sum([
#         baseline_acc_road - acc for frac, acc in road_results.items() if frac > 0
#     ]) / len([f for f in road_results.keys() if f > 0])
#     metrics["ROAD Avg Drop"] = avg_road_drop
#     print("\n=== Running Simplicity Evaluation ===")
#     simplicity_score = compute_simplicity(inputs, concept_activations, num_bins=20)
#     print(f"Simplicity (I(X;C)): {simplicity_score:.4f}")
#     metrics["Simplicity"] = simplicity_score
#     print("\n=== Running Broadness Evaluation ===")
#     broadness_score, activation_rates = compute_broadness(concept_activations, threshold=0.5)
#     print(f"Broadness: {broadness_score:.4f}")
#     metrics["Broadness"] = broadness_score
#     plt.figure(figsize=(10, 6))
#     concept_indices = list(range(len(activation_rates)))
#     activation_values = [activation_rates[i] for i in concept_indices]
#     plt.bar(concept_indices[:20], activation_values[:20])
#     plt.axhline(y=broadness_score, color="r", linestyle="--", label=f"Average: {broadness_score:.2f}")
#     plt.title("Concept Activation Rates (Broadness)")
#     plt.xlabel("Concept Index")
#     plt.ylabel("Activation Rate")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(figures_dir / f"{method}_concept_activation_rates.png", dpi=200, bbox_inches="tight")
#     plt.close()
#     print("\n=== Running Fidelity Evaluation ===")
#     fidelity_score = compute_fidelity(concept_activations, labels, num_bins=20)
#     print(f"Fidelity (I(C;Y)): {fidelity_score:.4f}")
#     metrics["Fidelity"] = fidelity_score
#     print("\n=== Evaluation Complete ===")
#     print("Results Summary:")
#     for metric, value in metrics.items():
#         print(f"{metric}: {value:.4f}")
#     print(f"\nVisualizations saved to {figures_dir}")
#     print(f"Metrics saved to {metrics_file}")
#     print(f"ROAR models saved to {roar_models_dir}")

# if __name__ == "__main__":
#     main()

"""
evaluate_explanations.py

Evaluate CRP or CRAFT explanations using a suite of metrics and save:
  - metrics CSV
  - figures (MoRF/ROAR curves, comparisons, etc.)

Design goals:
- Each helper does one job.
- Clear comments before each function.
- Minimal “magic”: explicit filenames, paths, and flow.
"""

"""scripts/evaluate_explanations.py

Lightweight evaluation runner for explanation heatmaps.

This script is intentionally written to be:
- Import-safe: importing this module (or running `--help`) does not import torch.
- Easy to follow: each function has a short description comment and a focused responsibility.

Typical workflow:
  1) Generate explanations (e.g. with `scripts/dump_crp_explanations.py`) which writes:
     - inputs.pt, labels.pt, heatmaps.pt (and a manifest.json)
  2) Run this evaluator on that folder to compute metrics.

If torch cannot be imported on your machine, this script will still show `--help`,
but actual evaluation will exit with a clear error explaining that torch is required.
"""
"""
scripts/evaluate_explanations.py

Evaluate saved explanations with a small suite of haecxai metrics.

Design goals:
- Safe to import / safe to run `--help` even if torch is broken.
- Torch imported lazily only when evaluation actually runs.
- Each function has a short comment describing its job.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict


# What it does: Import torch only when needed.
def ensure_torch():
    """Return torch, or raise SystemExit with a clear torch/DLL error message."""
    try:
        import torch  # type: ignore
    except Exception as e:
        raise SystemExit(
            "PyTorch failed to import (DLL load error). Fix torch first to run evaluation.\n\n"
            f"Original error: {type(e).__name__}: {e}"
        )
    return torch


# What it does: Load a torch-saved tensor (CPU map).
def load_tensor(path: Path):
    """Load a tensor (or tensor-like object) from disk using torch.load()."""
    torch = ensure_torch()
    return torch.load(path, map_location="cpu")


# What it does: Load inputs/labels/heatmaps from a results directory.
def load_results(results_dir: Path):
    """Load inputs.pt, labels.pt, heatmaps.pt from a directory."""
    inputs = load_tensor(results_dir / "inputs.pt")
    labels = load_tensor(results_dir / "labels.pt")
    heatmaps = load_tensor(results_dir / "heatmaps.pt")
    return inputs, labels, heatmaps


# What it does: Optionally load a model checkpoint as a full torch model object.
def load_model(checkpoint: Path | None):
    """Load a full saved torch model (torch.save(model)). Return None if not provided."""
    if checkpoint is None:
        return None
    torch = ensure_torch()
    ckpt = torch.load(checkpoint, map_location="cpu")
    if hasattr(ckpt, "eval") and callable(getattr(ckpt, "eval")):
        return ckpt.eval()
    raise ValueError(
        "Unsupported checkpoint: provide a full torch model object saved with torch.save(model)."
    )


# What it does: Compute a small metric set using haecxai.metrics.
def compute_metrics(
    model: Any | None,
    inputs: Any,
    targets: Any,
    attributions: Any,
    *,
    n_samples: int = 3,
    subset_size: int = 5,
    k: int = 5,
    xai: str = "CRP",
) -> Dict[str, float]:
    """Compute metrics; faithfulness metrics require a model, complexity does not."""
    from haecxai.metrics.simplicity import compute_complexity
    out: Dict[str, float] = {}

    # model-free metric
    out["complexity"] = float(compute_complexity(attributions))

    # model-based metrics
    if model is not None:
        from haecxai.metrics.faithfulness import (
            compute_faithfulness,
            compute_faithfulness_correlation,
        )
        out["faithfulness_correlation"] = float(
            compute_faithfulness_correlation(
                model=model,
                inputs=inputs,
                targets=targets,
                attributions=attributions,
                n_samples=n_samples,
                subset_size=subset_size,
            )
        )
        out["faithfulness"] = float(
            compute_faithfulness(
                model=model,
                inputs=inputs,
                targets=targets,
                attributions=attributions,
                k=k,
                xai=xai,
            )
        )

    return out


# What it does: Build CLI parser.
def build_parser() -> argparse.ArgumentParser:
    """Create argparse parser for explanation evaluation."""
    p = argparse.ArgumentParser(
        description="Evaluate saved explanations with haecxai.metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--results_dir", required=True, help="Folder with inputs.pt, labels.pt, heatmaps.pt")
    p.add_argument("--out_json", default=None, help="Write metrics JSON here (default: <results_dir>/metrics.json)")
    p.add_argument("--no_model", action="store_true", help="Skip model-based metrics (faithfulness).")
    p.add_argument("--checkpoint", default=None, help="Optional torch model checkpoint (full model object).")
    p.add_argument("--xai", default="CRP", help="XAI method label passed to faithfulness metric.")
    return p


# What it does: Entrypoint.
def main(argv=None) -> None:
    """Parse args, load results, compute metrics, write JSON."""
    args = build_parser().parse_args(argv)

    results_dir = Path(args.results_dir)
    inputs, labels, heatmaps = load_results(results_dir)

    model = None
    if not args.no_model:
        model = load_model(Path(args.checkpoint) if args.checkpoint else None)

    metrics = compute_metrics(model, inputs, labels, heatmaps, xai=args.xai)

    out_path = Path(args.out_json) if args.out_json else (results_dir / "metrics.json")
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Metrics written to:", out_path.resolve())
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
