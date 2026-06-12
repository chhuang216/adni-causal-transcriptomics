"""SHAP explainability for heterogeneous treatment effects."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans

from .config import FIGURE_DPI, RANDOM_STATE, SHAP_BACKGROUND_CLUSTERS
from .data import pretty_gene_label


def build_shap_background(x_train: pd.DataFrame, n_clusters: int | None = None) -> np.ndarray:
    """K-means centroids of training visits (manuscript: 44 clusters)."""
    n_bg = min(n_clusters or SHAP_BACKGROUND_CLUSTERS, len(x_train))
    kmeans = KMeans(n_clusters=n_bg, random_state=RANDOM_STATE, n_init=10, max_iter=300)
    return kmeans.fit(x_train).cluster_centers_


def explain_dml_ite(
    dml_model,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    treatment_gene: str,
    covariate_genes: list[str],
) -> np.ndarray:
    """
    Attribute heterogeneous LinearDML effects to the ten-gene panel.

    The fitted DML model uses one treatment gene and the other nine genes as
    covariates; ITE heterogeneity is driven by the covariate block.
    """
    panel_genes = [treatment_gene, *covariate_genes]
    background = build_shap_background(x_train[panel_genes])

    def predict_ite(panel: np.ndarray) -> np.ndarray:
        covariates = panel[:, 1:]
        return np.asarray(dml_model.effect(covariates)).ravel()

    explainer = shap.KernelExplainer(predict_ite, background)
    return explainer.shap_values(x_test[panel_genes].values)


def explain_causal_forest_ite(
    cf_model,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    treatment_gene: str,
    covariate_genes: list[str],
) -> np.ndarray:
    panel_genes = [treatment_gene, *covariate_genes]
    background = build_shap_background(x_train[panel_genes])

    def predict_ite(panel: np.ndarray) -> np.ndarray:
        covariates = panel[:, 1:]
        return np.asarray(cf_model.predict(covariates)).ravel()

    explainer = shap.KernelExplainer(predict_ite, background)
    return explainer.shap_values(x_test[panel_genes].values)


def save_shap_bar_plot(
    shap_values: np.ndarray,
    x_test: pd.DataFrame,
    gene_names: list[str],
    mapping: dict[str, str],
    title: str,
    output_path,
) -> None:
    labels = [pretty_gene_label(g, mapping) for g in gene_names]
    shap.summary_plot(
        shap_values,
        x_test[gene_names],
        feature_names=labels,
        plot_type="bar",
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(16, 9)
    fig.suptitle(title)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
