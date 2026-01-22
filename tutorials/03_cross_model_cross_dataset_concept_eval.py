# %% [markdown]
# # HAEC Tutorial 03 — Cross-model & cross-dataset concept-XAI evaluation (CRAFT + TCAV)
#
# **Datasets**
# - PCAM (medical, torchvision)
# - COCO (binary person task)
#
# **Models**
# - ConvNeXt Tiny (modern CNN)
# - Swin Tiny (transformer-ish)
#
# **Concept-based methods**
# - CRAFT dump (script)
# - TCAV dump (script)
#
# **Evaluation**
# - Always via `scripts/evaluate_explanations.py`
# - Produce a comparison table and plots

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
from torchvision import datasets, transforms, models

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# %% [markdown]
# ## 1) Datasets
# - PCAM is always available via torchvision
# - COCO requires COCO_ROOT

# %%
tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

# PCAM
data_root = ensure_dir(Path("data"))
pcam_train = datasets.PCAM(root=str(data_root), split="train", download=True, transform=tfm)
pcam_test  = datasets.PCAM(root=str(data_root), split="test",  download=True, transform=tfm)

pcam_train = Subset(pcam_train, list(range(512)))
pcam_test  = Subset(pcam_test,  list(range(128)))

pcam_train_loader = DataLoader(pcam_train, batch_size=16, shuffle=True, num_workers=0)
pcam_test_loader  = DataLoader(pcam_test,  batch_size=16, shuffle=False, num_workers=0)

# COCO
COCO_ROOT = os.environ.get("COCO_ROOT", "")
if not COCO_ROOT:
    raise RuntimeError("Set COCO_ROOT for this tutorial.")

from torchvision.datasets import CocoDetection
img_dir = Path(COCO_ROOT) / "train2017"
ann_file = Path(COCO_ROOT) / "annotations" / "instances_train2017.json"

base = CocoDetection(root=str(img_dir), annFile=str(ann_file), transform=tfm)
TARGET_CAT_ID = 1

class CocoBinaryPerson(torch.utils.data.Dataset):
    def __len__(self): return len(base)
    def __getitem__(self, idx):
        img, anns = base[idx]
        label = 1 if any(a.get("category_id") == TARGET_CAT_ID for a in anns) else 0
        return img, torch.tensor(label, dtype=torch.long)

coco = CocoBinaryPerson()
coco_train = Subset(coco, list(range(512)))
coco_test  = Subset(coco, list(range(512, 640)))

coco_train_loader = DataLoader(coco_train, batch_size=8, shuffle=True, num_workers=0)
coco_test_loader  = DataLoader(coco_test,  batch_size=8, shuffle=False, num_workers=0)

# %% [markdown]
# ## 2) Models (ConvNeXt + Swin)
# We’ll train very briefly (demo-level).

# %%
def build_convnext():
    m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, 2)
    return m

def build_swin():
    m = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
    m.head = nn.Linear(m.head.in_features, 2)
    return m

# %% [markdown]
# ## 3) Tiny training helper

# %%
def quick_train(model, train_loader, test_loader, epochs=1):
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()

    def eval_acc():
        model.eval()
        tot, cor = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                cor += (pred == yb).sum().item()
                tot += xb.size(0)
        return cor / max(tot, 1)

    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        print(f"epoch={ep} test_acc={eval_acc():.3f}")
    return model.to("cpu")

# %% [markdown]
# ## 4) Train per dataset+model and run dumps + evaluations
# For each run we:
# - save dataset.pt
# - save model.pt
# - dump CRAFT explanations
# - dump TCAV explanations (with a small concept set)
# - evaluate using HAEC

# %%
from torchvision.utils import save_image

def make_dataset_pt(loader, out_path: Path, n=64):
    inputs_list, labels_list = [], []
    for xb, yb in loader:
        inputs_list.append(xb)
        labels_list.append(yb)
        if sum(t.size(0) for t in inputs_list) >= n:
            break
    inputs = torch.cat(inputs_list, dim=0)[:n]
    labels = torch.cat(labels_list, dim=0)[:n]
    torch.save({"inputs": inputs.cpu(), "labels": labels.cpu()}, out_path)
    return inputs, labels

def make_tcav_concepts(inputs, labels, concepts_root: Path, concept_name: str, concept_label: int):
    ensure_dir(concepts_root / concept_name)
    ensure_dir(concepts_root / "random")
    cdir = concepts_root / concept_name
    rdir = concepts_root / "random"

    ci = 0
    ri = 0
    for i in range(inputs.size(0)):
        img = inputs[i]
        y = int(labels[i])
        if y == concept_label and ci < 20:
            save_image(img, cdir / f"{concept_name}_{i}.png")
            ci += 1
        if ri < 20:
            save_image(img, rdir / f"rand_{i}.png")
            ri += 1

def eval_results(results_dir: Path, ckpt: Path, xai_name: str) -> dict:
    out_json = results_dir / "metrics.json"
    run([
        "python", "scripts/evaluate_explanations.py",
        "--results_dir", str(results_dir),
        "--out_json", str(out_json),
        "--checkpoint", str(ckpt),
        "--xai", xai_name,
    ])
    return json.loads(out_json.read_text(encoding="utf-8"))

# %%
runs_root = ensure_dir(Path("runs") / "tutorial03_cross")

experiments = [
    ("pcam", pcam_train_loader, pcam_test_loader, build_convnext, "layer_name", "features.7"),  # convnext-ish layer
    ("pcam", pcam_train_loader, pcam_test_loader, build_swin,     "layer_name", "features.7"),  # best-effort default
    ("coco", coco_train_loader, coco_test_loader, build_convnext, "layer_name", "features.7"),
    ("coco", coco_train_loader, coco_test_loader, build_swin,     "layer_name", "features.7"),
]

all_rows = []

for ds_name, tr, te, build_fn, _ln_key, layer_name in experiments:
    model_name = build_fn.__name__.replace("build_", "")
    exp_dir = ensure_dir(runs_root / f"{ds_name}_{model_name}")

    # train model
    m = quick_train(build_fn(), tr, te, epochs=1)
    ckpt = exp_dir / "model.pt"
    torch.save(m, ckpt)

    # dataset pack for dump scripts
    dataset_pt = exp_dir / "dataset.pt"
    inputs, labels = make_dataset_pt(te, dataset_pt, n=64)

    # dump CRAFT
    craft_dir = ensure_dir(exp_dir / "craft")
    run([
        "python", "scripts/dump_craft_explanations.py",
        "--output-dir", str(craft_dir),
        "--checkpoint", str(ckpt),
        "--device", device,
    ])

    # dump TCAV
    concepts_root = ensure_dir(exp_dir / "tcav_concepts")
    # choose a concept label for each dataset
    if ds_name == "pcam":
        make_tcav_concepts(inputs, labels, concepts_root, concept_name="tumor", concept_label=1)
    else:
        make_tcav_concepts(inputs, labels, concepts_root, concept_name="person", concept_label=1)

    tcav_dir = ensure_dir(exp_dir / "tcav")
    run([
        "python", "scripts/dump_tcav_explanations.py",
        "--dataset_pt", str(dataset_pt),
        "--concepts_root", str(concepts_root),
        "--results_dir", str(tcav_dir),
        "--checkpoint", str(ckpt),
        "--arch", model_name if model_name != "swin" else "swin_t",
        "--layer_name", "layer4" if "resnet" in model_name else layer_name,
    ])

    # evaluate both
    craft_metrics = eval_results(craft_dir, ckpt, "CRAFT")
    tcav_metrics  = eval_results(tcav_dir,  ckpt, "TCAV")

    for method, met in [("CRAFT", craft_metrics), ("TCAV", tcav_metrics)]:
        all_rows.append({
            "dataset": ds_name,
            "model": model_name,
            "method": method,
            "simplicity": met.get("simplicity"),
            "complexity": met.get("complexity"),
            "broadness": met.get("broadness"),
            "fidelity": met.get("fidelity"),
        })

# %% [markdown]
# ## 5) Report table + plots

# %%
import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame(all_rows)
df

# %%
# Plot: group by dataset+model, compare methods
for (ds_name, model_name), g in df.groupby(["dataset", "model"]):
    plt.figure()
    g2 = g.set_index("method")[["simplicity", "complexity", "broadness", "fidelity"]]
    g2.plot(kind="bar")
    plt.title(f"HAEC metrics — {ds_name} + {model_name}")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
