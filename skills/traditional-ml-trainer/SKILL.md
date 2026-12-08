---
name: traditional-ml-trainer
description: >
  In-process hyperparameter-search (HPO) engine and model factory for classical
  ML on tabular biomedical data. One entry point (create_estimator /
  create_searcher / create_searchers) covers six base models (rf, ert, svm,
  gbdt, xgb, lgb) plus a vote ensemble, and six search strategies (random, grid,
  halving, bayes, optuna, bohb). Imported as a Python module by training scripts
  and other skills - it has no server.
version: 0.1.0
kind: tool
---

# traditional-ml-trainer

## Overview

A reusable model factory + HPO engine for the classical-ML stack used across the
biomedical pipelines (PC-Kb, ProtCrown, NPI-1M feature-engineering). It is an
**in-process Python library** (import `servers/traditional-ml-trainer/model_parameters`
via the gateway's `core.py`), not a service endpoint - training scripts and other
skills call it directly, so no server restart is required when its code changes.

Three concerns are covered:

1. **Model factory** - `create_estimator(task_type, model_type, **fixed)` builds a
   fitted-ready sklearn / xgboost / lightgbm estimator. The six base models are
   `rf` (RandomForest), `ert` (ExtraTrees), `svm` (SVR/SVC), `gbdt`
   (GradientBoosting), `xgb` (XGBoost), `lgb` (LightGBM). `vote` builds a
   VotingClassifier (classification) / VotingRegressor (regression) over those
   six.
2. **HPO engine** - `create_searcher(search_type, estimator, search_model_params,
   searcher_params)` wraps the estimator in one of six search strategies. The
   search spaces are scipy.stats distributions defined per model in
   `<model>_parameters(task_type, search_type, random_state)`, consumed directly
   by the sampling strategies (`random` / `bayes` / `optuna`) and materialised
   into a small explicit grid for `grid` / `halving`.
3. **Ensemble** - `vote` aggregates the six base models' default configurations.
   Classification supports both **hard** (majority label) and **soft** (averaged
   class probabilities) voting; regression uses mean prediction (the regression
   analogue of soft voting). It has no internal HPO - the trainer treats it as a
   fixed, default-only model.

Design notes:

- **`n_jobs=1` is forced** on rf / ert / xgb / lgb inside `create_estimator` so
  parallelism lives only at the searcher level (avoids nested loky OOM on
  Windows spawn).
- **`bayes` is a torch-free Gaussian-Process optimizer** (`OptunaSearchCV` +
  `GPSamplerTorchFree`, a sklearn `GaussianProcessRegressor` + Expected
  Improvement sampler). This deliberately avoids skopt 0.10.2 (segmentation fault
  under the current scikit-learn on real OneHot pipelines) and optuna's built-in
  `GPSampler` (needs `torch`). `optuna` uses the distinct TPE sampler.
- The caller is responsible for the **leakage-safe Pipeline** (preprocessing fit
  per-fold / per-fit). The factory returns estimators only; wrap them in a
  `ColumnTransformer` + `Pipeline` before fitting on raw tables.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| HPO engine API | `create_estimator` / `create_searcher` / `create_searchers`; `SUPPORTED_MODELS`; `SEARCH_STRATEGIES` | `references/hpo_engine.md` |
| Vote ensemble | `VotingClassifier` (hard/soft) / `VotingRegressor` over the six bases | `references/voting_ensemble.md` |

> Each module listed above is self-contained. Read the reference file for the
> function's / model's Task, Input, Output, Examples, and Errors.
