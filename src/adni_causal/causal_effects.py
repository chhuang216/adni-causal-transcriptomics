"""Average treatment effect estimation with DoWhy, Linear DML, and causal forest."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from dowhy import CausalModel
from econml.dml import LinearDML
from econml.grf import CausalForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from .config import (
    CAUSAL_FOREST_SUBSAMPLE,
    CAUSAL_FOREST_TREES,
    DML_CV_FOLDS,
    DML_MAX_DEPTH,
    DML_MIN_SAMPLES_LEAF,
    DML_N_ESTIMATORS,
    RANDOM_STATE,
    TEST_SIZE,
    TOP_N_EFFECTS,
)


def _rf_nuisance_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=DML_N_ESTIMATORS,
        max_depth=DML_MAX_DEPTH,
        min_samples_leaf=DML_MIN_SAMPLES_LEAF,
        bootstrap=True,
        random_state=RANDOM_STATE,
    )


def _other_genes(columns: pd.Index, treatment_gene: str, n_covariates: int) -> list[str]:
    others = [c for c in columns if c != treatment_gene]
    return others[:n_covariates]


def split_train_test(
    x: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def estimate_dowhy_effects(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, float]:
    """Gene-by-gene back-door OLS with the remaining genes as confounders."""
    effects: dict[str, float] = {}
    n_covariates = len(x_train.columns) - 1
    for gene in x_train.columns:
        covariates = _other_genes(x_train.columns, gene, n_covariates)
        try:
            df_model = pd.DataFrame(
                {
                    "gene": x_train[gene].values,
                    "outcome": y_train.values,
                    **{c: x_train[c].values for c in covariates},
                }
            )
            model = CausalModel(
                data=df_model,
                treatment="gene",
                outcome="outcome",
                common_causes=covariates,
            )
            estimand = model.identify_effect()
            estimate = model.estimate_effect(
                estimand, method_name="backdoor.linear_regression"
            )
            effects[gene] = float(estimate.value)
        except Exception:
            continue
    return effects


def estimate_dml_effects(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, float]:
    """Linear DML with random-forest nuisances and 2-fold cross-fitting."""
    effects: dict[str, float] = {}
    y = y_train.values.ravel()
    n_covariates = len(x_train.columns) - 1
    for gene in x_train.columns:
        try:
            t = x_train[gene].values.reshape(-1, 1)
            covariates = x_train[_other_genes(x_train.columns, gene, n_covariates)].values
            dml = LinearDML(
                model_y=_rf_nuisance_model(),
                model_t=_rf_nuisance_model(),
                discrete_treatment=False,
                cv=DML_CV_FOLDS,
                random_state=RANDOM_STATE,
            )
            dml.fit(y, t, X=covariates)
            effects[gene] = float(np.mean(dml.effect(covariates)))
        except Exception:
            continue
    return effects


def estimate_causal_forest_effects(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = CAUSAL_FOREST_TREES,
) -> dict[str, float]:
    """Generalized random forest with honest splitting (manuscript settings)."""
    effects: dict[str, float] = {}
    y = y_train.values.ravel()
    n_covariates = len(x_train.columns) - 1
    n_samples = max(1, math.ceil(len(x_train) * CAUSAL_FOREST_SUBSAMPLE))

    for gene in x_train.columns:
        try:
            t = x_train[gene].values.reshape(-1, 1)
            covariates = x_train[_other_genes(x_train.columns, gene, n_covariates)].values
            cf = CausalForest(
                n_estimators=n_estimators,
                max_depth=10,
                min_samples_leaf=5,
                honest=True,
                inference=False,
                max_samples=n_samples,
                random_state=RANDOM_STATE,
            )
            cf.fit(covariates, t, y)
            effects[gene] = float(np.mean(cf.predict(covariates)))
        except Exception:
            continue
    return effects


def top_genes_by_effect(effects: dict[str, float], n: int = TOP_N_EFFECTS) -> list[str]:
    return sorted(effects, key=lambda g: abs(effects[g]), reverse=True)[:n]


def fit_dml_for_gene(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    treatment_gene: str,
    covariate_genes: list[str],
) -> LinearDML:
    t = x_train[treatment_gene].values.reshape(-1, 1)
    covariates = x_train[covariate_genes].values
    y = y_train.values.ravel()
    dml = LinearDML(
        model_y=_rf_nuisance_model(),
        model_t=_rf_nuisance_model(),
        discrete_treatment=False,
        cv=DML_CV_FOLDS,
        random_state=RANDOM_STATE,
    )
    dml.fit(y, t, X=covariates)
    return dml


def fit_causal_forest_for_gene(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    treatment_gene: str,
    covariate_genes: list[str],
) -> CausalForest:
    t = x_train[treatment_gene].values.reshape(-1, 1)
    covariates = x_train[covariate_genes].values
    y = y_train.values.ravel()
    n_samples = max(1, math.ceil(len(x_train) * CAUSAL_FOREST_SUBSAMPLE))
    cf = CausalForest(
        n_estimators=CAUSAL_FOREST_TREES,
        max_depth=10,
        min_samples_leaf=5,
        honest=True,
        inference=False,
        max_samples=n_samples,
        random_state=RANDOM_STATE,
    )
    cf.fit(covariates, t, y)
    return cf
