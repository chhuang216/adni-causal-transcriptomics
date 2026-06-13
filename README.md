# ADNI Causal Inference — Peripheral Blood Transcriptomics

Reproducible code for causal discovery, treatment-effect estimation, and SHAP explainability on ADNI peripheral-blood gene expression, as described in:

> Huang, C.-H., Batarseh, F. A., & Ullah, A. *Prioritizing blood transcriptomic candidates for Alzheimer’s disease using a causal‑inference‑inspired AI workflow.*

## Overview

The pipeline follows the manuscript workflow:

1. Variance-filter raw expression (τ = 0.01), then z-standardize for modeling.
2. Reconstruct causal graphs with **PC** and **FCI** on the top 100 variable genes plus binary diagnosis.
3. Estimate average treatment effects on the **top 10** genes (other 9 as confounders) using **DoWhy**, **Linear DML**, and an honest **causal forest**.
4. Attribute heterogeneous effects with **SHAP** (44-cluster K-means background).

## Repository layout

```
├── run_analysis.py          # CLI entry point
├── requirements.txt
├── src/adni_causal/         # Analysis package
│   ├── pipeline.py          # End-to-end workflow
│   ├── causal_discovery.py
│   ├── causal_effects.py
│   ├── shap_analysis.py
│   └── ...
├── scripts/
│   └── hgu219extraction.R   # Bioconductor probe annotation
├── data/                    # Local ADNI files (not in git)
├── figures/                 # Generated plots (not in git)
└── results/                 # JSON summaries (not in git)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## Data preparation

See [data/README.md](data/README.md). In short:

1. Place ADNI expression data in `data/` (e.g. `geneExpressionDataWithADcondition.csv`).
2. Run `Rscript scripts/hgu219extraction.R` to create `data/hgu219_probe_to_gene_mapping.csv`.
3. Run `python scripts/prepare_merged_data.py` to create `data/merged_output.csv`.

## Run analysis

```bash
python run_analysis.py
```

Optional paths:

```bash
python run_analysis.py --data data/merged_output.csv --figures-dir figures --results-dir results
```

Outputs:

- **figures/** — PC/FCI graphs, variance plots, ATE bar charts, SHAP summaries
- **results/summary.json** — effect estimates and run metadata

## Software versions

The manuscript used Python 3.9 with scikit-learn 1.3, causal-learn 0.1.3, DoWhy 0.9.2, EconML 0.15, and SHAP 0.44. Python 3.10–3.11 is recommended for closest replication. See `requirements.txt` for dependencies.

## Citation

If you use this code, please cite the manuscript and acknowledge ADNI:

> Data used in the preparation of this article were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (https://adni.loni.usc.edu/).

## License

MIT License — see [LICENSE](LICENSE).
