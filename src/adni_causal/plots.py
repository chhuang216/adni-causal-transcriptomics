"""Figure generation for variance, ATE, and SHAP outputs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURE_DPI, VARIANCE_TAU
from .data import pretty_gene_label


def _knee_variance_tau(variances: pd.Series) -> float | None:
    """Optional elbow estimate (manuscript reports ~0.0103 via KneeLocator)."""
    try:
        from kneed import KneeLocator

        x = range(len(variances))
        knee = KneeLocator(x, variances.values, curve="convex", direction="decreasing")
        if knee.knee is not None:
            return float(variances.iloc[knee.knee])
    except Exception:
        return None
    return None


def plot_variance_distribution(
    variances: pd.Series,
    figures_dir,
) -> int:
    figures_dir.mkdir(parents=True, exist_ok=True)
    knee_tau = _knee_variance_tau(variances)

    plt.figure(figsize=(16, 6))
    plt.plot(variances.values)
    plt.axhline(y=VARIANCE_TAU, color="r", linestyle="--", label=f"tau = {VARIANCE_TAU}")
    if knee_tau is not None:
        plt.axhline(y=knee_tau, color="orange", linestyle=":", label=f"knee ≈ {knee_tau:.4f}")
    plt.title("Gene Variance Distribution")
    plt.xlabel("Gene Rank")
    plt.ylabel("Variance")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "gene_variance_distribution.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(variances.values[:500])
    plt.axhline(y=VARIANCE_TAU, color="r", linestyle="--")
    if knee_tau is not None:
        plt.axhline(y=knee_tau, color="orange", linestyle=":")
    plt.title("Top 100 Genes — Variance")
    plt.xlabel("Gene Rank (up to 100)")
    plt.ylabel("Variance")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figures_dir / "gene_variance_top100.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()

    n_high_variance = int((variances > VARIANCE_TAU).sum())
    return n_high_variance


def plot_top_effects(
    effects: dict[str, float],
    mapping: dict[str, str],
    title: str,
    output_path,
    n: int = 10,
) -> None:
    top = sorted(effects, key=lambda g: abs(effects[g]), reverse=True)[:n]
    labels = [pretty_gene_label(g, mapping) for g in top]
    values = [effects[g] for g in top]

    plt.figure(figsize=(16, 6))
    plt.bar(labels, values)
    plt.axhline(0, color="gray", linestyle="--")
    plt.xticks(rotation=90)
    plt.ylabel("Estimated Effect")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()


def plot_dml_ite_distribution(
    ite: np.ndarray,
    y_test: pd.Series,
    figures_dir,
) -> None:
    plt.figure(figsize=(16, 9))
    sns.histplot(ite, bins=15, kde=True, color="#4C72B0", alpha=0.75)
    plt.xlabel("Individual treatment effect (LinearDML)")
    plt.ylabel("Count")
    plt.title("Distribution of treatment-effect estimates")
    plt.tight_layout()
    plt.savefig(figures_dir / "dml_ite_distribution.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()

    df_plot = pd.DataFrame({"ITE": ite, "DX": y_test.values})
    plt.figure(figsize=(16, 9))
    sns.violinplot(
        data=df_plot, x="DX", y="ITE", hue="DX", inner="box", width=0.7,
        palette=["#4C72B0", "#55A868"], legend=False,
    )
    plt.xticks([0, 1], ["CN", "AD"])
    plt.xlabel("Clinical diagnosis")
    plt.ylabel("Individual treatment effect")
    plt.title("Treatment-effect distribution by diagnosis")
    plt.tight_layout()
    plt.savefig(figures_dir / "dml_ite_violin.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
