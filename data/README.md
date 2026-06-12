# Data

This repository does **not** ship ADNI microarray data. You must obtain it from the [ADNI database](https://adni.loni.usc.edu/) and prepare two local files:

## Required files

| File | Description |
|------|-------------|
| `merged_output.csv` | Merged ADNI gene-expression and clinical diagnosis table (64 participants × probe-level features). Must include `PTID`, `VISCODE`, `DX`, and probe-set columns. |
| `hgu219_probe_to_gene_mapping.csv` | Probe-to-HGNC symbol map for Affymetrix Human Genome U219 (GPL13667). |

## Generate probe mapping

From the repository root (requires R and Bioconductor `hgu219.db`):

```bash
Rscript scripts/hgu219extraction.R
```

## Prepare merged expression data

1. Download ADNI gene-expression and clinical tables from [adni.loni.usc.edu](https://adni.loni.usc.edu/).
2. Merge on `PTID` and `VISCODE`.
3. Drop rows with missing values.
4. Average probes that map to the same HGNC symbol (→ ~16,381 features).
5. Save the result as `data/merged_output.csv`.

If you already have `geneExpressionDataWithADcondition.csv` in `data/`:

```bash
python scripts/prepare_merged_data.py
```

Z-standardization (mean 0, SD 1) is applied automatically when you run `python run_analysis.py`.

The `DX` column should contain clinical labels (`CN`, `MCI`, `Dementia`). The analysis binarizes diagnosis as CN = 0 and cognitive impairment (MCI or Dementia) = 1.

**Do not commit ADNI data to a public repository.** ADNI data-use agreements prohibit redistribution.
