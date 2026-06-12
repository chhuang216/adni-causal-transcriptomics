"""Data loading and preprocessing."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import MERGED_DATA_FILE, PROBE_MAPPING_FILE, VARIANCE_TAU

META_COLUMNS = frozenset({"DX", "DX_binary", "PTID", "VISCODE"})


def load_probe_mapping(path=None) -> dict[str, str]:
    mapping_path = path or PROBE_MAPPING_FILE
    mapping_df = pd.read_csv(mapping_path)
    mapping_df = mapping_df.dropna(subset=["PROBEID", "SYMBOL"])
    return dict(zip(mapping_df["PROBEID"], mapping_df["SYMBOL"]))


def load_merged_data(path=None) -> pd.DataFrame:
    data_path = path or MERGED_DATA_FILE
    if not data_path.exists():
        raise FileNotFoundError(
            f"Merged dataset not found at {data_path}. "
            "Place ADNI merged expression data there (see data/README.md)."
        )
    return pd.read_csv(data_path)


def add_binary_diagnosis(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["DX_binary"] = out["DX"].replace({"CN": 0, "Dementia": 1, "MCI": 1})
    if out["DX_binary"].isna().any():
        unknown = out.loc[out["DX_binary"].isna(), "DX"].unique()
        raise ValueError(f"Unrecognized DX labels: {unknown}")
    return out


def get_gene_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def collapse_probes_to_genes(
    df: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """Average probe intensities that map to the same HGNC symbol (manuscript step)."""
    meta = df[[c for c in df.columns if c in META_COLUMNS]].copy()
    gene_cols = get_gene_columns(df)

    symbol_to_probes: dict[str, list[str]] = defaultdict(list)
    for probe in gene_cols:
        symbol = mapping.get(probe)
        if symbol is None:
            continue
        symbol_to_probes[symbol].append(probe)

    collapsed = {
        symbol: df[probes].mean(axis=1) if len(probes) > 1 else df[probes[0]]
        for symbol, probes in symbol_to_probes.items()
    }
    collapsed_df = pd.DataFrame(collapsed, index=df.index)
    return pd.concat([meta.reset_index(drop=True), collapsed_df.reset_index(drop=True)], axis=1)


def prepare_expression_matrix(
    df: pd.DataFrame,
    *,
    zscore: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return expression matrix and binary AD diagnosis outcome."""
    df = add_binary_diagnosis(df)
    gene_cols = get_gene_columns(df)
    x = df[gene_cols].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="any")
    y = df["DX_binary"].astype(int)
    if zscore:
        x = zscore_features(x)
    return x, y


def zscore_features(x: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    return pd.DataFrame(scaled, columns=x.columns, index=x.index)


def variance_filter(
    x: pd.DataFrame,
    tau: float = VARIANCE_TAU,
) -> tuple[pd.DataFrame, pd.Series]:
    variances = x.var().sort_values(ascending=False)
    selected = variances[variances > tau].index
    return x[selected], variances


def top_variable_genes(x: pd.DataFrame, n: int) -> list[str]:
    return x.var().sort_values(ascending=False).head(n).index.tolist()


def build_discovery_frame(
    x_scaled: pd.DataFrame,
    y: pd.Series,
    gene_names: list[str],
) -> pd.DataFrame:
    """Z-scored genes plus binary diagnosis for PC/FCI."""
    frame = x_scaled[gene_names].copy()
    frame["DX_binary"] = y.values
    return frame


def pretty_gene_label(gene_id: str, mapping: dict[str, str]) -> str:
    """Label for plots; handles both probe IDs and collapsed HGNC symbols."""
    if gene_id in mapping:
        symbol = mapping[gene_id]
        return f"{symbol}\n({gene_id})"
    return gene_id
