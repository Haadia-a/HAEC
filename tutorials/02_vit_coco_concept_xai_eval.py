# %% [markdown]
# # HAEC Tutorial 02 — ViT + MS-COCO (binary) + CRP + CRAFT + HAEC evaluation
#
# **Task**
# Turn MS-COCO into a simple binary classification:
# - label = 1 if "person" appears in the image
# - else 0
#
# **Pipeline**
# - Data processing
# - Quick training (small subset)
# - Generate concept-based explanations:
#   - CRP dump script
#   - CRAFT dump script
# - Evaluate with HAEC metrics + plots
#
# **Prereqs**
# - Set env var COCO_ROOT to a directory containing:
#   - train2017/
#   - annotations/instances_train2017.json

# %%
import os
import json
import subprocess
from pathlib import Path

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def run(cmd):
    print("\n[run]", " ".join(str(c) for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Command failed: {cmd}")
    return proc.stdout

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# %% [markdown]
# ## 1) COCO dataset wrapper (binary person/not-person)
# We keep this minimal and explicit.

# %%
COCO_ROOT = os.environ.get("COCO_ROOT", "")
if not COCO_ROOT:
    raise RuntimeError("Please set COCO_ROOT environment variable before running this tutorial.")

from torchvision.datasets import CocoDetection  # requires pycocotools installed

img_dir = Path(COCO_ROOT) / "train2017"
ann_file = Path(COCO_ROOT) / "annotations" / "instances_train2017.json"
if not img_dir.exists() or not ann_file.exists():
    raise RuntimeError("COCO_ROOT is set but required train2017/ or annotations file is missing.")

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

base = CocoDetection(root=str(img_dir), annFile=str(ann_file), transform=tfm)

TARGET_CAT_ID = 1  # COCO: person

class CocoBinaryPerson(torch.utils.data.Dataset):
    """Return (image, binary_label) where label=1 if person exists in annotations."""
    def __len__(self): return len(base)
    def __getitem__(self, idx):
        img, anns = base[idx]
        label = 1 if any(a.get("category_id") == TARGET_CAT_ID for a in anns) else 0
        return img, torch.tensor(label, dtype=torch.long)

ds = CocoBinaryPerson()

# small subset for tutorial
train_subset = Subset(ds, list(range(1024)))
test_subset  = Subset(ds, list(range(1024, 1280)))

train_loader = DataLoader(train_subset, batch_size=8, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_subset, batch_size=8, shuffle=False, num_workers=0)

# %% [markdown]
# ## 2) Model: ViT (binary head)

# %%
model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
model.heads.head = nn.Linear(model.heads.head.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train_one_epoch():
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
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
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)
    return correct / total

for epoch in range(1):
    loss, acc = train_one_epoch()
    test_acc = evaluate()
    print(f"epoch={epoch} train_loss={loss:.4f} train_acc={acc:.3f} test_acc={test_acc:.3f}")

# %% [markdown]
# ## 3) Materialize dataset.pt for dump scripts

# %%
runs_root = ensure_dir(Path("runs") / "tutorial02_vit_coco")
dataset_pt = runs_root / "dataset.pt"

inputs_list, labels_list = [], []
for xb, yb in test_loader:
    inputs_list.append(xb)
    labels_list.append(yb)
    if sum(t.size(0) for t in inputs_list) >= 64:
        break

inputs = torch.cat(inputs_list, dim=0)[:64]
labels = torch.cat(labels_list, dim=0)[:64]

torch.save({"inputs": inputs.cpu(), "labels": labels.cpu()}, dataset_pt)

ckpt = runs_root / "model.pt"
torch.save(model.cpu(), ckpt)
model.to(device)

# %% [markdown]
# ## 4) Dump CRP explanations

# %%
crp_dir = ensure_dir(runs_root / "crp")
run([
    "python", "scripts/dump_crp_explanations.py",
    "--dataset_pt", str(dataset_pt),
    "--checkpoint", str(ckpt),
    "--results_dir", str(crp_dir),
])

# %% [markdown]
# ## 5) Dump CRAFT explanations

# %%
craft_dir = ensure_dir(runs_root / "craft")
run([
    "python", "scripts/dump_craft_explanations.py",
    "--output-dir", str(craft_dir),
    "--checkpoint", str(ckpt),
    "--device", device,
])

# %% [markdown]
# ## 6) Evaluate both CRP and CRAFT with HAEC metrics

# %%
def eval_results(results_dir: Path, xai_name: str) -> dict:
    out_json = results_dir / "metrics.json"
    run([
        "python", "scripts/evaluate_explanations.py",
        "--results_dir", str(results_dir),
        "--out_json", str(out_json),
        "--checkpoint", str(ckpt),
        "--xai", xai_name,
    ])
    return json.loads(out_json.read_text(encoding="utf-8"))

crp_metrics = eval_results(crp_dir, "CRP")
craft_metrics = eval_results(craft_dir, "CRAFT")

# %% [markdown]
# ## 7) Plot

# %%
import pandas as pd
import matplotlib.pyplot as plt

headline = ["simplicity", "complexity", "broadness", "fidelity"]
df = pd.DataFrame([
    {"method": "CRP", **{k: crp_metrics.get(k) for k in headline}},
    {"method": "CRAFT", **{k: craft_metrics.get(k) for k in headline}},
]).set_index("method")

df

# %%
plt.figure()
df[headline].plot(kind="bar")
plt.title("HAEC metrics on COCO-person (ViT) — concept XAI comparison")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
