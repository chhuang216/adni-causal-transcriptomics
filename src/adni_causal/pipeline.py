"""End-to-end ADNI causal inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from .causal_discovery import plot_directed_graph, plot_graph_comparison, run_fci, run_pc
from .causal_effects import (
    estimate_causal_forest_effects,
    estimate_dml_effects,
    estimate_dowhy_effects,
    fit_causal_forest_for_gene,
    fit_dml_for_gene,
    split_train_test,
    top_genes_by_effect,
)
from .config import (
    FIGURES_DIR,
    MERGED_DATA_FILE,
    PROBE_MAPPING_FILE,
    RESULTS_DIR,
    TOP_N_DISCOVERY,
    TOP_N_EFFECTS,
    VARIANCE_TAU,
)
from .data import (
    build_discovery_frame,
    load_merged_data,
    load_probe_mapping,
    prepare_expression_matrix,
    top_variable_genes,
    variance_filter,
    zscore_features,
)
from .plots import plot_dml_ite_distribution, plot_top_effects, plot_variance_distribution
from .shap_analysis import explain_causal_forest_ite, explain_dml_ite, save_shap_bar_plot


def run_pipeline(
    data_path: Path | None = None,
    mapping_path: Path | None = None,
    figures_dir: Path | None = None,
    results_dir: Path | None = None,
) -> dict:
    """
    Run the manuscript workflow:

    1. Z-standardize expression (expects preprocessed merged table).
    2. Variance filter with tau = 0.01.
    3. PC/FCI on the top 100 variable genes + binary diagnosis.
    4. ATE estimation on the top 10 variable genes (other 9 as confounders).
    5. SHAP attribution of heterogeneous DML / causal-forest effects.
    """
    figures_dir = figures_dir or FIGURES_DIR
    results_dir = results_dir or RESULTS_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw = load_merged_data(data_path or MERGED_DATA_FILE)
    mapping = load_probe_mapping(mapping_path or PROBE_MAPPING_FILE)

    # Step 1–2: variance filter on raw expression, then z-score (τ is defined pre-scaling)
    x_raw, y = prepare_expression_matrix(raw, zscore=False)
    x_filtered, variances = variance_filter(x_raw, tau=VARIANCE_TAU)
    n_high_var = plot_variance_distribution(variances, figures_dir)
    print(f"High-variance features (tau > {VARIANCE_TAU}): {n_high_var}")

    x_scaled = zscore_features(x_raw)

    # Step 3: causal discovery on top-100 panel with binary diagnosis
    discovery_genes = top_variable_genes(x_raw, TOP_N_DISCOVERY)
    discovery_frame = build_discovery_frame(x_scaled, y, discovery_genes)
    graph_pc, _ = run_pc(discovery_frame, discovery_genes, mapping)
    graph_fci, _ = run_fci(discovery_frame, discovery_genes, mapping)
    plot_directed_graph(graph_pc, "Causal Discovery via PC Algorithm", figures_dir / "pc.png")
    plot_directed_graph(graph_fci, "Causal Discovery via FCI Algorithm", figures_dir / "fci.png")
    overlap = plot_graph_comparison(graph_pc, graph_fci, figures_dir / "pc_fci_comparison.png")
    print(f"PC/FCI directed-edge overlap: {overlap['overlap_pct']}%")

    # Step 4: ATE estimation on top-10 variance genes (ranked on raw scale, modeled z-scored)
    effect_genes = top_variable_genes(x_raw, TOP_N_EFFECTS)
    x_panel = x_scaled[effect_genes]
    x_train, x_test, y_train, y_test = split_train_test(x_panel, y)

    dowhy_effects = estimate_dowhy_effects(x_train, y_train)
    dml_effects = estimate_dml_effects(x_train, y_train)
    cf_effects = estimate_causal_forest_effects(x_train, y_train)

    plot_top_effects(
        dowhy_effects, mapping, "DoWhy Causal Effects of Top 10 Genes",
        figures_dir / "dowhy_top10_genes.png",
    )
    plot_top_effects(
        dml_effects, mapping, "Double ML Effects of Top 10 Genes",
        figures_dir / "doubleml_top10_genes.png",
    )
    plot_top_effects(
        cf_effects, mapping, "Causal Forest Effects of Top 10 Genes",
        figures_dir / "causalforest_top10_genes.png",
    )

    # Cross-estimator concordance (manuscript reports rank correlation > 0.91)
    common = sorted(set(dml_effects) & set(cf_effects) & set(dowhy_effects))
    rank_stats: dict[str, float] = {}
    if len(common) >= 3:
        dml_vals = [abs(dml_effects[g]) for g in common]
        cf_vals = [abs(cf_effects[g]) for g in common]
        dw_vals = [abs(dowhy_effects[g]) for g in common]
        rank_stats["spearman_dml_cf"] = float(spearmanr(dml_vals, cf_vals).statistic)
        rank_stats["spearman_dml_dowhy"] = float(spearmanr(dml_vals, dw_vals).statistic)
        rank_stats["spearman_cf_dowhy"] = float(spearmanr(cf_vals, dw_vals).statistic)
        print(f"Spearman rho (|ATE|) DML vs CF: {rank_stats['spearman_dml_cf']:.3f}")
        print(f"Spearman rho (|ATE|) DML vs DoWhy: {rank_stats['spearman_dml_dowhy']:.3f}")

    # Step 5: SHAP on the top-10 panel (DML gene with largest |ATE| as treatment)
    top_dml_genes = top_genes_by_effect(dml_effects, TOP_N_EFFECTS)
    shap_gene = top_dml_genes[0] if top_dml_genes else effect_genes[0]
    shap_covariates = [g for g in effect_genes if g != shap_gene]

    if len(shap_covariates) >= 1:
        dml_model = fit_dml_for_gene(x_train, y_train, shap_gene, shap_covariates)
        cf_model = fit_causal_forest_for_gene(x_train, y_train, shap_gene, shap_covariates)

        panel_genes = [shap_gene, *shap_covariates]
        shap_dml = explain_dml_ite(dml_model, x_train, x_test, shap_gene, shap_covariates)
        shap_cf = explain_causal_forest_ite(cf_model, x_train, x_test, shap_gene, shap_covariates)

        save_shap_bar_plot(
            shap_dml, x_test, panel_genes, mapping,
            "SHAP — Double ML treatment effects",
            figures_dir / "shap_dml_bar.png",
        )
        save_shap_bar_plot(
            shap_cf, x_test, panel_genes, mapping,
            "SHAP — Causal Forest treatment effects",
            figures_dir / "shap_causal_forest_bar.png",
        )

        ite = dml_model.effect(x_test[shap_covariates].values).ravel()
        plot_dml_ite_distribution(ite, y_test, figures_dir)

    summary = {
        "n_samples": int(len(raw)),
        "n_features": int(x_scaled.shape[1]),
        "n_high_variance_features": n_high_var,
        "variance_tau": VARIANCE_TAU,
        "discovery_genes": discovery_genes,
        "effect_panel_genes": effect_genes,
        "graph_overlap": overlap,
        "rank_correlations": rank_stats,
        "dowhy_effects": dowhy_effects,
        "dml_effects": dml_effects,
        "causal_forest_effects": cf_effects,
        "shap_treatment_gene": shap_gene,
    }

    results_path = results_dir / "summary.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Results written to {results_path}")
    print(f"Figures written to {figures_dir}")
    return summary
