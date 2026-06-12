#!/usr/bin/env python3
"""Create data/merged_output.csv from a raw ADNI expression export.

Steps aligned with the manuscript:
  1. Drop rows with missing values
  2. Collapse multi-probe genes by averaging mapped HGNC symbols

Z-standardization is applied in run_analysis.py (not here) so scaling is done once.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adni_causal.data import (  # noqa: E402
    collapse_probes_to_genes,
    get_gene_columns,
    load_probe_mapping,
)

DEFAULT_INPUT = REPO_ROOT / "data" / "geneExpressionDataWithADcondition.csv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "merged_output.csv"
DEFAULT_MAPPING = REPO_ROOT / "data" / "hgu219_probe_to_gene_mapping.csv"


def prepare(
    input_path: Path,
    output_path: Path,
    mapping_path: Path,
    *,
    collapse: bool = True,
) -> None:
    df = pd.read_csv(input_path).dropna()
    mapping = load_probe_mapping(mapping_path)

    if collapse:
        df = collapse_probes_to_genes(df, mapping)

    gene_cols = get_gene_columns(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(
        f"Wrote {len(df)} samples x {len(gene_cols)} expression features -> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare merged ADNI expression CSV.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument(
        "--no-collapse",
        action="store_true",
        help="Skip probe-to-gene averaging (not recommended for manuscript replication).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")
    if not args.mapping.exists():
        raise SystemExit(
            f"Mapping not found: {args.mapping}\n"
            "Run: Rscript scripts/hgu219extraction.R"
        )

    prepare(
        args.input,
        args.output,
        args.mapping,
        collapse=not args.no_collapse,
    )


if __name__ == "__main__":
    main()
