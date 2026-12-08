---
name: data-imputation
description: |
  Impute missing values in an ml_features feature table. Three methods: median
  (per-column median/mode), KNN (sklearn KNNImputer), and model-based iterative
  imputation (sklearn IterativeImputer with a configurable estimator). Also
  compares imputation quality across strategies via a built-in
  imputation-comparison visualization (distribution overlays + filled-value
  fidelity with 1-Wasserstein distance). Produces a complete feature table
  ready for downstream modelling.
version: 0.2.0
kind: tool
---

# Data Imputation

## Overview

Fill missing values in a feature table (CSV) using one of four methods:
median, KNN, model-based iterative imputation, or MICE (Multiple Imputation
by Chained Equations). The output is a complete
feature table; the imputation method, params, and per-column report are
returned in the API response. The model-based
method uses sklearn's IterativeImputer with an internal estimator 鈥?it does not
invoke external modelling skills. The MICE method uses the miceforest package (LightGBM predictors) and emits multiple complete datasets.

The skill also ships a built-in imputation-comparison visualization
(`viz_impute_compare`): given the original table and one or more imputed
tables, it renders a distribution-comparison panel and a filled-value fidelity
panel. The pre-imputation missing/anomaly overview is owned by the
`data-exploration` skill instead.

## Module table

| Module | Purpose | Reference |
|--------|---------|-----------|
| Imputation | Median, KNN, model-based (iterative), and MICE imputation | `references/imputation.md` |
| Imputation comparison | Pre/post imputation diagnostics across strategies | `references/imputation.md` |

