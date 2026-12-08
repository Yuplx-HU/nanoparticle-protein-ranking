---
name: feature-selection
description: >
  Atomic, independently-callable supervised feature-selection interfaces for
  biomedical ML: LASSO (L1 screening), ElasticNet (L1 + L2) ranking,
  SVM-RFE, Random Forest, and XGBoost importance ranking, plus a focused
  regularization-comparison view. Each endpoint runs ONE method and returns that
  method's own feature ranking (and an optional selected subset) plus a
  self-describing summary. Combining methods (set intersection, model comparison,
  SHAP) is the caller's job, not this skill's.
version: 0.4.2
kind: tool
---

# feature-selection

## Overview

Supervised feature selection for biomedical ML, delivered as six independent
endpoints - one per method (plus a focused regularization-comparison view). Each
endpoint consumes a candidate feature table and a target, runs a single
selection/ranking algorithm, and returns that method's own ranking
(`ranking.csv`), the selected subset (`selected.csv`), a self-describing
`summary.json` (with a method-specific caveat), and an optional bar chart. The
skill deliberately does NOT intersect, compare, or explain methods - those
reconciliation steps (and SHAP) belong to the caller.

The methods map onto two functional roles from the biomarker evidence chain:
`fs_lasso` is Role 2 (screening / dimensionality reduction); `fs_elasticnet`,
`fs_svm_rfe`, `fs_rf`, and `fs_xgboost` are Role 3 (importance ranking). They
legitimately produce different rankings because they measure different
"importance" dimensions - that divergence is expected, not an error.

Beyond point selection, `fs_lasso` renders the glmnet-style three-panel LASSO
figure (coefficient path + K-fold CV curve with lambda.min / lambda.1se + SVM-RFE
parallel validation). `fs_regularization_compare` is the focused diagnostic view:
it fits Ridge / Lasso / ElasticNet across a log-spaced alpha grid and plots each
one's test-set performance (R^2 for regression, accuracy for classification)
against log10(alpha) on one panel - the article-style "regularization path" of
generalization performance. It complements the coefficient path by showing how
much regularization (and which penalty) the data tolerates before predictive
performance collapses. `fs_elasticnet` adds the L1 + L2 regularizer
(generalization of LASSO) that tolerates correlated descriptors better than pure
LASSO.

Every endpoint z-scores the numeric feature matrix before selection by default
(`standardize=True`). This is mandatory for the scale-sensitive linear methods
(LASSO, SVM-RFE) so multi-scale features are penalised comparably, and harmless
for the scale-invariant tree methods (RF, XGBoost). Because standardization is
built in, the caller never has to pre-standardize the table; pass
`standardize=false` only when the input is already standardized.

## Functional roles

This skill is organised around the functional division of labour in a biomarker
/ diagnostic-model evidence chain. Each selection method is an independent tool
that answers ONE question. The caller combines them.

### The six roles (only some are implemented here)

| # | Role | Question it answers | Implemented here |
|---|------|---------------------|------------------|
| 1 | Biological prior screening | Which candidates are biologically plausible? (WGCNA modules, DEGs) | NO - out of scope |
| 2 | Screening (dimensionality reduction) | Which variables survive regularised shrinkage? | `fs_lasso` |
| 3 | Importance ranking | Among candidates, which matter most? | `fs_svm_rfe`, `fs_rf`, `fs_xgboost` |
| 4 | Model comparison / validation | Which MODEL generalises (AUC heatmap across cohorts)? | NO - caller's job |
| 5 | External validation | Does the same method converge across independent cohorts? | NO - caller's job |
| 6 | Explanation | Per-sample, how does each variable push the prediction? | NO - SHAP left to caller |

Role 1 (WGCNA / DEG) is deliberately excluded from this skill. Roles 4-6 are
left to the caller because they are study-design / interpretation steps, not
atomic feature-selection operations.

### What each implemented method answers

- `fs_lasso` (Role 2): "which variables survive L1 shrinkage".
- `fs_svm_rfe` (Role 3): "what is the elimination order by the SVM margin".
- `fs_rf` (Role 3): "what is the Mean Decrease Gini / permutation importance".
- `fs_xgboost` (Role 3): "what is the gain / cover / weight contribution".

### The cross-method difference principle

LASSO, SVM-RFE, RF, and XGBoost rank features differently BECAUSE they measure
different importance dimensions:

- LASSO - linear, independent contribution under L1 shrinkage.
- SVM-RFE - contribution to the maximum-margin hyperplane.
- RF - reduction of impurity / accuracy when the feature is perturbed.
- XGBoost - gradient / coverage / frequency of use in boosted trees.

A disagreement between two rankings is NOT a contradiction. It means the
methods weight different aspects of the data. The caller should expect
divergent rankings and decide how to reconcile them (intersection, voting,
stacking, or external validation).

### Validation rule

Do NOT validate by intersecting methods on the same training data - the shared
noise makes the intersection meaningless. Run the SAME method (or the same
selected set) on INDEPENDENT cohorts and check convergence. An intersection
across methods is only a hypothesis-generating shortlist, not evidence of
robustness.

## Calling caveats (anti-patterns)

This skill supplies atomic selection primitives. How they are combined is the
caller's responsibility. The points below are the mistakes this skill is
explicitly designed to avoid.

### Independent validation, not same-data intersection

A common but invalid pattern: run LASSO and SVM-RFE on the SAME training data,
take the set intersection, and call those "robust biomarkers". The two methods
share the same noise, so the intersection can be driven by that shared noise
rather than by a real signal.

Real validation = run the SAME method (or the same selected set) on INDEPENDENT
cohorts and check convergence. An intersection across methods is only a
hypothesis-generating shortlist, not evidence of robustness.

### Importance != biological effect

- LASSO coefficients are biased by L1 shrinkage: `|coef|` ranks selection
  strength, not effect size. A larger `|coef|` is not "more important
  biologically".
- Random Forest MDG (default) systematically over-weights high-variance /
  continuous features. Prefer permutation importance (MDA) for an unbiased
  ranking when sample size allows.
- XGBoost `gain` / `cover` / `weight` measure different things and rank
  differently by design - disagreement between them is expected, not a
  contradiction.
- SVM-RFE order depends on the training-set composition; with small bio sample
  sizes it is sensitive to which samples are drawn.

### Method choice follows the question, not the fashion

- Need to shrink 20 000 candidates to a tractable set → `fs_lasso` (Role 2).
- Need an importance ranking of already-relevant candidates → `fs_svm_rfe`,
  `fs_rf`, or `fs_xgboost` (Role 3).
- Suspect non-linear effects / interactions → prefer `fs_xgboost` or `fs_rf`
  over LASSO (a linear model).
- Small-n data → keep `fs_xgboost` `max_depth` low and `n_estimators` moderate;
  large parameter spaces overfit.

### SHAP is explanation, not selection

SHAP explains, per sample, how each feature pushes the prediction. It is NOT a
secondary feature-selection tool - re-ranking features by absolute SHAP value
and taking a Top-N re-uses the same model's perspective (self-confirming, not
independent). Use SHAP to interpret the final model, not to pick features.

### Leakage guard before selection

Run selection only after data cleaning (see `data-imputation`). Never let a
prediction target leak into the candidate feature matrix - drop target columns
(and `skip_columns` in the imputation step) before calling any endpoint here,
or every ranking is invalid.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| Linear methods | LASSO (Role 2 screening), ElasticNet (Role 3 ranking), regularization-compare (diagnostic view) | `references/linear-methods.md` |
| SVM-RFE ranking | Recursive elimination by SVM margin (Role 3) | `references/svm-rfe.md` |
| Random Forest ranking | Gini (MDG) / permutation (MDA) importance (Role 3) | `references/rf.md` |
| XGBoost ranking | Gain / cover / weight importance (Role 3) | `references/xgboost.md` |

> Each module listed above is self-contained. Read the reference file for the
> endpoint's Task, Input, Output, Examples, and Errors.
