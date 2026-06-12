#!/usr/bin/env python3
"""Run the ADNI causal inference analysis pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from adni_causal.config import DATA_DIR, FIGURES_DIR, MERGED_DATA_FILE, PROBE_MAPPING_FILE, RESULTS_DIR
from adni_causal.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Causal inference on ADNI peripheral-blood gene expression."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=MERGED_DATA_FILE,
        help="Path to merged ADNI expression CSV (default: data/merged_output.csv)",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=PROBE_MAPPING_FILE,
        help="Path to hgu219 probe-to-gene mapping CSV",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory for generated figures",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for JSON summaries",
    )
    args = parser.parse_args()

    if not args.data.exists():
        print(
            f"Error: data file not found at {args.data}\n"
            f"Place your merged ADNI dataset in {DATA_DIR}/ (see data/README.md).",
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.mapping.exists():
        print(
            f"Error: probe mapping not found at {args.mapping}\n"
            "Generate it with: Rscript scripts/hgu219extraction.R",
            file=sys.stderr,
        )
        sys.exit(1)

    run_pipeline(
        data_path=args.data,
        mapping_path=args.mapping,
        figures_dir=args.figures_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
