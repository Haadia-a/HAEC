# %% [markdown]
# # HAEC Tutorial 01 — ResNet50 + PCAM (medical) + CRP + TCAV + HAEC evaluation
#
# **Goal**
# - Train a real model (quickly) on a medical dataset (PCAM).
# - Generate **concept-based explanations** using your dump scripts:
#   - CRP dump
#   - TCAV dump (new script)
# - Evaluate using HAEC metrics via `scripts/evaluate_explanations.py`.
# - Plot results.
#
# **Outputs**
# - `runs/tutorial01/crp/inputs.pt labels.pt heatmaps.pt metrics.json`
# - `runs/tutorial01/tcav/inputs.pt labels.pt heatmaps.pt metrics.json`

# %%
import json
import subprocess
from pathlib import Path

# %%
def ensure_dir(p: Path) -> Path:
    """Create directory if needed and return it."""
    p.mkdir(parents=True, exist_ok=True)
    return p

def run(cmd):
    """Run command and raise readable errors."""
    print("\n[run]", " ".join(str(c) for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Command failed: {cmd}")
    return proc.stdout

# %% [markdown]
# ## 1) Imports + device

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# %% [markdown]
# ## 2) Dataset processing (PCAM)
# We use torchvision's PCAM and standard normalization.
# We'll train on a small subset (tutorial-friendly).

# %%
data_root = ensure_dir(Path("data"))
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_ds = datasets.PCAM(root=str(data_root), split="train", download=True, transform=transform)
test_ds  = datasets.PCAM(root=str(data_root), split="test",  download=True, transform=transform)

train_subset = Subset(train_ds, list(range(min(512, len(train_ds)))))
test_subset  = Subset(test_ds,  list(range(min(128, len(test_ds)))))

train_loader = DataLoader(train_subset, batch_size=16, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_subset,  batch_size=16, shuffle=False, num_workers=0)

# %% [markdown]
# ## 3) Model: ResNet50 (binary head)
# PCAM is binary classification, so we adjust the final layer.

# %%
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# %% [markdown]
# ## 4) Quick training loop (1–2 epochs)
# This is not meant for best accuracy; it's to show the full HAEC pipeline.

# %%
def train_one_epoch():
    """Train for one epoch."""
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device).long()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * xb.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += xb.size(0)
    return loss_sum / total, correct / total

def evaluate():
    """Evaluate on test subset."""
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device).long()
            logits = model(xb)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)
    return correct / total

# %%
for epoch in range(2):
    loss, acc = train_one_epoch()
    test_acc = evaluate()
    print(f"epoch={epoch} train_loss={loss:.4f} train_acc={acc:.3f} test_acc={test_acc:.3f}")

# %% [markdown]
# ## 5) Save a small evaluation tensor-pack for dump scripts
# Your dump scripts accept:
# - `--dataset_pt` pointing to a `.pt` dict: `{'inputs','labels'}`

# %%
runs_root = ensure_dir(Path("runs") / "tutorial01_resnet50_pcam")
dataset_pt = runs_root / "dataset.pt"

# collect a small fixed batch-set from test data for explanation generation
inputs_list, labels_list = [], []
for xb, yb in test_loader:
    inputs_list.append(xb)
    labels_list.append(yb)
    if sum(t.size(0) for t in inputs_list) >= 64:
        break

inputs = torch.cat(inputs_list, dim=0)[:64]
labels = torch.cat(labels_list, dim=0)[:64]

torch.save({"inputs": inputs.cpu(), "labels": labels.cpu()}, dataset_pt)
print("Wrote", dataset_pt, inputs.shape, labels.shape)

# %% [markdown]
# ## 6) Save model checkpoint for dump scripts
# Dump scripts may accept a checkpoint path. We store the full model object (simplest).

# %%
ckpt = runs_root / "model.pt"
torch.save(model.cpu(), ckpt)
model.to(device)
print("Wrote", ckpt)

# %% [markdown]
# ## 7) Generate CRP explanations (dump script)
# This uses your existing `scripts/dump_crp_explanations.py`.
# Output folder becomes a `results_dir` for evaluation.

# %%
crp_dir = ensure_dir(runs_root / "crp")

run([
    "python", "scripts/dump_crp_explanations.py",
    "--dataset_pt", str(dataset_pt),
    "--checkpoint", str(ckpt),
    "--results_dir", str(crp_dir),
])

# %% [markdown]
# ## 8) Build concept folders for TCAV
# TCAV needs a concept image folder structure:
# `concepts_root/<concept_name>/*.png` and `concepts_root/random/*.png`
#
# For a tutorial, we'll create concept folders from PCAM samples:
# - concept: "tumor" (label=1)
# - random: "random" (mixed)

# %%
from torchvision.utils import save_image

concepts_root = ensure_dir(runs_root / "tcav_concepts")
tumor_dir = ensure_dir(concepts_root / "tumor")
rand_dir  = ensure_dir(concepts_root / "random")

# populate with a few images from the dataset pack
for i in range(inputs.size(0)):
    img = inputs[i]
    y = int(labels[i])
    if y == 1 and len(list(tumor_dir.glob("*.png"))) < 20:
        save_image(img, tumor_dir / f"tumor_{i}.png")
    if len(list(rand_dir.glob("*.png"))) < 20:
        save_image(img, rand_dir / f"rand_{i}.png")

print("tumor images:", len(list(tumor_dir.glob("*.png"))))
print("random images:", len(list(rand_dir.glob("*.png"))))

# %% [markdown]
# ## 9) Generate TCAV explanations (new dump script)

# %%
tcav_dir = ensure_dir(runs_root / "tcav")

run([
    "python", "scripts/dump_tcav_explanations.py",
    "--dataset_pt", str(dataset_pt),
    "--concepts_root", str(concepts_root),
    "--results_dir", str(tcav_dir),
    "--checkpoint", str(ckpt),
    "--arch", "resnet50",
    "--layer_name", "layer4",
])

# %% [markdown]
# ## 10) Evaluate explanations with HAEC metrics (script)
# We call `scripts/evaluate_explanations.py` exactly like your repo.

# %%
def eval_results(results_dir: Path) -> dict:
    """Run evaluator and return metrics dict."""
    out_json = results_dir / "metrics.json"
    run([
        "python", "scripts/evaluate_explanations.py",
        "--results_dir", str(results_dir),
        "--out_json", str(out_json),
        "--checkpoint", str(ckpt),
        "--xai", results_dir.name.upper(),
    ])
    return json.loads(out_json.read_text(encoding="utf-8"))

crp_metrics = eval_results(crp_dir)
tcav_metrics = eval_results(tcav_dir)

print("CRP keys:", list(crp_metrics.keys()))
print("TCAV keys:", list(tcav_metrics.keys()))

# %% [markdown]
# ## 11) Plot metrics nicely

# %%
import pandas as pd
import matplotlib.pyplot as plt

headline = ["simplicity", "complexity", "broadness", "fidelity"]
rows = []
for name, m in [("CRP", crp_metrics), ("TCAV", tcav_metrics)]:
    rows.append({k: m.get(k, None) for k in headline} | {"method": name})

df = pd.DataFrame(rows).set_index("method")
df

# %%
plt.figure()
df[headline].plot(kind="bar")
plt.title("HAEC metrics on PCAM (ResNet50) — concept XAI comparison")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
