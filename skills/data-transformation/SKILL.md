---
name: data-transformation
description: |
  Outlier diagnosis (IQR, Z-score, Shapiro-Wilk, Grubbs), numeric standardization
  (min-max / z-score) and discretization (equal-width / equal-frequency / custom
  edges) for a tabular CSV. Returns transformed tables, per-column reports and
  publication-grade figures. Fills the gap between data-exploration and modelling.
version: 0.1.0
kind: tool
---

# Data Transformation

## Overview

Three atomic operations on numeric columns of a CSV table: outlier diagnosis,
standardization, discretization. Each endpoint writes a table plus a figure and
returns absolute paths together with a plain-dict summary.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| Outlier report | IQR fences, Z-score flags, Shapiro-Wilk normality, Grubbs test; standardized boxplots + raw-scale fence plot | `references/transformations.md` |
| Standardization | Min-max and z-score of one numeric column, with before/after statistics and distribution panels | `references/transformations.md` |
| Discretization | Equal-width / equal-frequency / custom-edge bins, per-bin counts and bar chart | `references/transformations.md` |

All endpoints are read-only with respect to the input file. Statistical
thresholds are explicit parameters, not hidden defaults.
