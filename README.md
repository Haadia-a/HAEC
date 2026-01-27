# HAEC
Code for Library "HAEC" (haecxai) - HA Evaluation of Concept-Based Explainable Artificial Intelligence Methods. Built on Pytorch.

# HAEC: HA Evaluation of Concept-Based Explainable AI

HAEC is a PyTorch-based evaluation framework and software library for the **quantitative evaluation of concept-based explainable artificial intelligence (CXAI)** methods.  
It provides a unified, extensible, and reproducible pipeline for assessing concept-based explanations across multiple complementary evaluation dimensions.

---

## Overview

Concept-based XAI methods aim to explain model behavior using **human-interpretable concepts** rather than low-level input features. While this abstraction improves semantic interpretability, it fundamentally changes what an explanation represents and, consequently, how it should be evaluated. Most existing XAI evaluation metrics were originally designed for feature-attribution methods and cannot be directly applied to CXAI without conceptual and technical adaptation.

HAEC addresses this gap by providing a **concept-aware evaluation framework** that reformulates established evaluation metrics to operate explicitly at the concept level. The framework is method-agnostic, decouples explanation generation from evaluation, and supports reproducible, offline analysis of concept-based explanations across models, datasets, and CXAI approaches.

---

## Key Features

- Evaluation designed explicitly for concept-based explanations  
- Six complementary evaluation dimensions grounded in XAI literature  
- Concept-level reformulation of established evaluation metrics  
- Offline evaluation pipeline enabling reproducibility  
- Extensible architecture for new CXAI methods and metrics  
- PyTorch-based implementation compatible with all major operating systems  

---

## Evaluation Dimensions

HAEC organizes metrics into six evaluation categories:

1. **Completeness**  
   Measures how well the identified concepts collectively account for the model’s prediction.

2. **Correctness**  
   Quantifies alignment between concept relevance scores and ground-truth or expected semantic associations.

3. **Faithfulness**  
   Assesses whether concept attributions reflect the true causal behavior of the underlying model.

4. **Robustness**  
   Evaluates the stability of concept explanations under controlled perturbations or removals.

5. **Sensitivity**  
   Measures how explanation outputs change in response to systematic variations in inputs or concepts.

6. **Simplicity**  
   Captures interpretability-related properties such as sparsity, compactness, and concept quality.

All metrics operate on **concept representations**, not raw feature attributions.

---

## Repository Structure

```text
haec/
├── docs/                # Documentation and help files
├── scripts/             # Explanation dumping and evaluation scripts
├── src/
│   └── haecxai/
│       ├── explainers/  # CXAI method interfaces
│       ├── metrics/
│       │   ├── common/        # Shared utilities (masking, discretization, evaluation)
│       │   ├── completeness/
│       │   ├── correctness/
│       │   ├── faithfulness/
│       │   ├── robustness/
│       │   ├── sensitivity/
│       │   └── simplicity/
│       └── modelhelpers/      # Model and dataset utilities
├── tests/               # Unit and integration tests
├── tutorials/           # End-to-end evaluation examples
└── README.md

'''
```

## Installation

HAEC is implemented in Python and built on PyTorch.

pip install -e .

## Requirements

Python ≥ 3.8

PyTorch ≥ 1.11

NumPy, SciPy, scikit-learn, matplotlib

The library is compatible with Linux, macOS, and Windows.

## Usage Workflow

HAEC follows a two-stage evaluation workflow:

1- Dump concept-based explanations
2- Evaluate dumped explanations using selected metrics

This separation ensures reproducibility and enables fair comparison across CXAI methods.

### Step 1: Dump Concept-Based Explanations

Template scripts are provided for extracting and storing explanations:

python scripts/dump_tcav_explanations.py
python scripts/dump_crp_explanations.py
python scripts/dump_craft_explanations.py


These scripts serve as extensible templates. New CXAI methods can be integrated by implementing a dumping script that outputs explanations in the standardized HAEC format.

### Step 2: Evaluate Explanations

Once explanations are stored, evaluation is performed independently:

python scripts/evaluate_explanations.py


Users can configure:

Evaluation dimensions

Individual metrics

Concept sets

Models and datasets

Metrics can also be invoked directly through the HAEC API for customized evaluation pipelines.

## Tutorials

The tutorials/ directory provides executable examples demonstrating:

Concept-based evaluation on CNNs (ResNet50, PCAM dataset)

Vision Transformer evaluation using COCO concepts

Cross-model and cross-dataset evaluation

Robustness and sensitivity analysis at the concept level

Tutorials are designed as practical starting points and can be adapted to new datasets and CXAI methods.

## Testing

HAEC includes automated tests covering:

Metric correctness and numerical stability

Faithfulness and sensitivity behavior

Concept-level consistency

Module imports and integration

Run all tests using:

pytest tests/

## Design Principles

HAEC is guided by the following principles:

Concept-first evaluation, avoiding direct reuse of feature-attribution assumptions

Separation of explanation generation and evaluation

Reproducibility through offline evaluation and fixed explanation storage

Extensibility for future CXAI methods and metrics

Transparency via explicit metric definitions and assumptions

## Disclaimer

HAEC does not introduce new evaluation metrics.
Instead, it adapts and reformulates existing XAI evaluation metrics to operate rigorously at the concept level.
Evaluation results should be interpreted comparatively and within the assumptions of each metric.

## Citation

If you use HAEC in your research, please cite us. 

## Acknowledgements

This work builds upon prior research in explainable AI evaluation.
Generative AI tools were used to assist with language formalization and code documentation.

## License
