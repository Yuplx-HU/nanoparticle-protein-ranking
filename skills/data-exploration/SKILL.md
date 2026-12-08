---
name: data-exploration
description: |
  Publication-grade data-exploration plots for ML datasets plus raw-table
  profiling and missing-value diagnosis. Covers target distribution analysis,
  mutual-information feature importance, correlation heatmaps, descriptive
  statistics, distribution grids, grouped comparisons, regression scatter,
  normality / group-difference tests, table profiling (numeric/string type
  classification per column with an optional type-consistency bar chart), the
  missing-value indicator matrix with per-column missingness predictability
  (shadow-matrix / MAR signal), and Little's MCAR test. Every plot exports PNG
  + vector PDF/SVG, and statistical tables export as CSV.
version: 0.2.2
kind: tool
---

# Data Exploration Visualization

## Overview

Plot EDA figures for a modelling dataset from CSV files. No trained model
required — just the feature table and target where needed.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| Distribution & group comparison | Target distribution / class balance, univariate grids, per-class box/violin, regression scatter+fit, normality Q-Q, ANOVA/Kruskal group-diff tests | `references/distribution-group.md` |
| Feature importance | Mutual-information ranking (single-target or per-subtask aggregation) | `references/feature-importance.md` |
| Correlation | Masked lower-triangle correlation heatmap (Pearson/Spearman/Kendall) | `references/correlation.md` |
| Dataset preview | Cheap first-look at a table — column list, row count, and sample rows — without loading the file (scales to 1 GB+ CSV/Excel) | `references/dataset-preview.md` |
| Missing-value handling (diagnosis; imputation forthcoming) | Raw-table profiling (numeric/string/mixed/`empty` type classification, string-value distribution, optional type-consistency bar chart); the missing-value indicator matrix with per-column missingness predictability (shadow-matrix / MAR signal); and Little's MCAR test | `references/missing-value-handling.md` |

> Each module listed above is self-contained. Read the reference file for
> endpoints, params, input/output structures, usage examples, and error
> explanations.
