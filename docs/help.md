# HAEC / haecxai Scripts & Tutorials — Quick Help (Dev-Friendly)

This repo includes:
- **Generation scripts** that dump explanation artifacts to disk (e.g., heatmaps).
- **Evaluation scripts** that compute metrics from those artifacts.
- **Tutorial scripts** that demonstrate usage across models, datasets, and concept methods.

This document shows how to sanity-check scripts and run them end-to-end.

---

## A. Quick sanity checks (fastest “is everything wired correctly?”)

### 1) Syntax check (no execution)
Run these to catch SyntaxErrors and invalid imports:
```powershell
python -m py_compile scripts\dump_crp_explanations.py
python -m py_compile scripts\dump_craft_explanations.py
python -m py_compile scripts\evaluate_explanations.py
