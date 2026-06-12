# Extract Affymetrix hgu219 probe-to-gene mappings (Bioconductor hgu219.db).
# Run from repository root:
#   Rscript scripts/hgu219extraction.R

library(hgu219.db)
library(AnnotationDbi)

output_file <- file.path("data", "hgu219_probe_to_gene_mapping.csv")
dir.create(dirname(output_file), showWarnings = FALSE, recursive = TRUE)

probe_to_gene <- select(
  hgu219.db,
  keys = keys(hgu219.db),
  columns = "SYMBOL",
  keytype = "PROBEID"
)

write.csv(probe_to_gene, file = output_file, row.names = FALSE)
cat("Probe-to-gene mapping saved to:", output_file, "\n")
