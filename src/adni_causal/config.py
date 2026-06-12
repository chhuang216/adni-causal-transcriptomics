"""Configuration defaults for the ADNI causal inference pipeline."""

from pathlib import Path

# Reproducibility
RANDOM_STATE = 42

# Paths (relative to repository root)
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

MERGED_DATA_FILE = DATA_DIR / "merged_output.csv"
PROBE_MAPPING_FILE = DATA_DIR / "hgu219_probe_to_gene_mapping.csv"

# Analysis parameters (manuscript defaults)
VARIANCE_TAU = 0.01
TOP_N_DISCOVERY = 100
TOP_N_EFFECTS = 10
PC_ALPHA = 0.05
FCI_ALPHA = 0.05
TEST_SIZE = 0.3

# Linear DML (EconML)
DML_N_ESTIMATORS = 100
DML_MAX_DEPTH = 8
DML_MIN_SAMPLES_LEAF = 5
DML_CV_FOLDS = 2

# Causal forest (EconML GRF: honest=True uses a 50/50 structure/estimation split)
CAUSAL_FOREST_TREES = 500
CAUSAL_FOREST_SUBSAMPLE = 0.7

# SHAP
SHAP_BACKGROUND_CLUSTERS = 44

# Plotting
FIGURE_DPI = 900
