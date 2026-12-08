# Imputation

Fill missing values in a feature table. Three separate endpoints, one per
imputation approach.

---

## imp_impute_median

### Task

Read a feature table CSV, fill missing values using median for numeric
columns and mode (most frequent value) for categorical columns. No
cross-column modelling — each column is imputed independently. Fast and
deterministic, suitable as a baseline or when feature relationships are
weak.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Path to feature table CSV or directory containing `features.csv` |
| `out_dir` | path | Yes | Output directory for imputed `features.csv` |
| `skip_columns` | list/str | No (default `null`) | Columns to exclude from imputation **and** from use as predictors (e.g. prediction targets). Neither imputed nor used to inform other columns; passed through unchanged. Comma-separated string or list. |

**Data structure — `data_path`**: CSV with header row, comma-separated. One
row per sample. Columns may be numeric (int/float) or categorical (string).
Identifier columns (`uniprot_id`, `SMILES`, `uid`, `smiles`, `uniprot`) are
automatically excluded from imputation. Every other column is imputed according
to its dtype (numeric -> median/mode/KNN/iterative; categorical -> mode). Column
types are inferred directly from the CSV dtypes.

**Excluding prediction targets (leakage prevention)**: pass prediction-target
columns via `skip_columns`. A skipped column is **neither imputed nor used as a
predictor** by the cross-column methods (KNN / iterative) — it is simply passed
through unchanged. This is essential: imputing a target fabricates labels, and
using a target to inform other columns' imputation leaks label information into
the features. `skip_columns` accepts a comma-separated string or a list; only
columns present in the table are skipped (unknown names are ignored). Skipped
columns appear in the per-column report with `method="skipped"` and keep their
original (possibly NaN) values in the output.

### Output

Directory: `<out_dir>/`.

- `<out_dir>/features.csv` — imputed feature table. Same columns as input.
  All NaN cells are filled — **except** those in any `skip_columns` (their
  original NaN, if present, are preserved). Columns with no missing values are
  never altered by any method.

API response: `features_csv`, `method`, `params`, `rows_in`, `rows_out`,
`cols_in`, `cols_out`, `n_columns_imputed`, `total_nan_before`,
`total_nan_after`, `data_status`, `imputation_report`.

**Downstream**: each method's `<out_dir>/features.csv` can be fed to the
`viz_impute_compare` endpoint of this same skill to compare imputation quality
across strategies - pass them via `strategy_paths={label: features.csv}`
(only paths are exchanged, never contents).

### Examples

**Normal usage**:
```
imp_impute_median(data_path="<workspace>/<dataset>/engineered",
                  out_dir="<workspace>/<dataset>/imputed")
```
→ Writes imputed features.csv.

**Missing file**:
```
imp_impute_median(data_path="<workspace>/<dataset>/nonexistent",
                  out_dir="<workspace>/<dataset>/imputed")
```
→ `FileNotFoundError: data_path not found`
→ Cause: the file or directory does not exist.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `data_path not found` | Path does not exist or lacks `features.csv` | Verify path |

---

## imp_impute_knn

### Task

Read a feature table CSV and fill missing numeric values using K-nearest-
neighbour interpolation across the entire numeric block — each sample's
missing values are imputed from its k nearest neighbours in the feature
space. Categorical columns use mode imputation. Suitable for small-to-medium
datasets where local structure matters.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Path to feature table CSV or directory containing `features.csv` |
| `out_dir` | path | Yes | Output directory |
| `k` | int | No (default `5`) | Number of neighbours |
| `skip_columns` | list/str | No (default `null`) | Columns to exclude from imputation **and** from use as predictors (e.g. prediction targets). Passed through unchanged. |

**Data structure — `data_path`**: CSV with header row, comma-separated. One
row per sample. Columns may be numeric (int/float) or categorical (string).
Identifier columns are automatically excluded from imputation.

Lower `k` preserves local detail but is noisier; higher `k` smooths the
imputation at the cost of blurring fine structure.

### Output

Same structure as `imp_impute_median`.

### Examples

**Normal usage**:
```
imp_impute_knn(data_path="<workspace>/<dataset>/engineered",
               out_dir="<workspace>/<dataset>/imputed", k=10)
```
→ KNN with 10 neighbours on the numeric block.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `data_path not found` | Path or file missing | Verify path |

---

## imp_impute_model

### Task

Read a feature table CSV and fill missing numeric values using sklearn's
IterativeImputer with a configurable internal estimator. The imputer models
each feature with missing values as a function of all other features in a
round-robin fashion. Categorical columns use mode. This is the most accurate
method for datasets where cross-column relationships are informative.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Path to feature table CSV or directory containing `features.csv` |
| `out_dir` | path | Yes | Output directory |
| `estimator` | str | No (default `"ert"`) | Base estimator for IterativeImputer: `"ert"` (ExtraTrees), `"rf"` (RandomForest), `"bayesian"` (BayesianRidge), `"linear"` (OLS) |
| `skip_columns` | list/str | No (default `null`) | Columns to exclude from imputation **and** from use as predictors (e.g. prediction targets). Passed through unchanged. |
| `random_state` | int | No (default `1412`) | Seed for reproducibility (estimator + imputer) |
| `max_iter` | int | No (default `20`) | Maximum imputation rounds. Higher = more convergence chances but slower |
| `tol` | float | No (default `1e-3`) | Convergence tolerance between rounds; lower = stricter, more rounds |
| `initial_strategy` | str | No (default `"mean"`) | Pre-iteration fill: `"mean"`, `"median"`, `"most_frequent"`, `"constant"` |
| `imputation_order` | str | No (default `"ascending"`) | Feature fill order: `"ascending"`, `"descending"`, `"roman"`, `"arabic"`, `"random"` |
| `sample_posterior` | bool | No (default `False`) | If `True`, sample imputed values stochastically; if `False`, use posterior mean |
| `n_nearest_features` | int \| null | No (default `null`) | If set, model each feature from only its N nearest features (regularisation); `null` = use all |

**Data structure — `data_path`**: CSV with header row, comma-separated. One
row per sample. Columns may be numeric (int/float) or categorical (string).
Identifier columns are automatically excluded from imputation.

`"ert"` (ExtraTrees) is the default — handles non-linear relationships well
without tuning. `"rf"` is similar but uses bagged trees. `"bayesian"`
(BayesianRidge) is faster and works well for linear-ish data. `"linear"`
(OLS) is the fastest but assumes pure linearity.

`max_iter` / `tol` control convergence: raise `max_iter` or lower `tol` if the
imputer stops before values stabilise. `initial_strategy` sets how missing
cells are seeded before the first round (`"mean"` is the sklearn default and
usually fine). `imputation_order` changes the round-robin sequence — `"random"`
can help break correlation artefacts. `sample_posterior=True` yields stochastic
imputations (re-run differs); keep `False` for deterministic output.
`n_nearest_features` regularises large feature spaces by limiting each model to
a feature subset. All of these are forwarded to sklearn's `IterativeImputer`;
categorical columns are imputed with mode regardless of these settings.

### Output

Same structure as `imp_impute_median`.

### Examples

**Normal usage — ExtraTrees**:
```
imp_impute_model(data_path="<workspace>/<dataset>/engineered",
                 out_dir="<workspace>/<dataset>/imputed", estimator="ert")
```

**RandomForest with fixed seed**:
```
imp_impute_model(data_path="<workspace>/<dataset>/engineered",
                 out_dir="<workspace>/<dataset>/imputed", estimator="rf",
                 random_state=42)
```

**Tuned convergence + robust initialisation**:
```
imp_impute_model(data_path="<workspace>/<dataset>/engineered",
                 out_dir="<workspace>/<dataset>/imputed", estimator="bayesian",
                 max_iter=50, tol=1e-4, initial_strategy="median",
                 imputation_order="random")
```
→ BayesianRidge estimator, up to 50 rounds at stricter tolerance, missing
cells seeded with column median, features imputed in random order.

**Invalid estimator**:
```
imp_impute_model(data_path="<workspace>/<dataset>/engineered",
                 out_dir="<workspace>/<dataset>/imputed", estimator="xgboost")
```
→ `ValueError: unknown estimator='xgboost'`
→ Cause: only `"ert"`, `"rf"`, `"bayesian"`, `"linear"` are valid.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `data_path not found` | Path or file missing | Verify path |
| `unknown estimator` | Estimator not in allowed set | Use `ert`, `rf`, `bayesian`, or `linear` |

---

## viz_impute_compare

### Task

Compare a pre-imputation (original) feature table against one or more
post-imputation strategies and render publication-grade diagnostic plots so
you can judge imputation quality before modelling. Two figures are produced:
a distribution-comparison panel (histogram + KDE overlays of the top-N most
affected columns, original vs each strategy) and a filled-value fidelity panel
(the imputed values overlaid on the original observed distribution for the
top-2 most-affected columns, annotated with the 1-Wasserstein distance to the
observed marginal — lower = closer to the original). A `nan_summary.csv`
records per-column before/after NaN counts. The pre-imputation missing-value
overview is NOT generated here; that colour-coded heatmap (missing +
mixed-type anomaly) is owned by the `data-exploration` skill.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `original_path` | path | No* | Path to the original (pre-imputation) feature table CSV |
| `strategy_paths` | dict | No* | `{label: features.csv}` for each imputed strategy |
| `base_dir` | path | No* | Directory-tree alternative: `<base>/features/features.csv` + `<base>/imputed/<strategy>/features.csv` |
| `out_dir` | path | No (default `<base>/imputation_viz` or `./imputation_viz`) | Output directory for figures + CSV |
| `top_n_dist` | int | No (default `4`) | Number of most-affected columns shown in the distribution panel |
| `per_column` | bool | No (default `True`) | When True, also write one figure per column that has missing values: `col_<column>_distribution` (numeric → original histogram + each strategy's KDE; categorical → per-category bars) and `col_<column>_fidelity` (numeric only → filled values vs original observed, with 1-Wasserstein distance). Skipped (un-imputed) columns still get a distribution figure but no fidelity figure. |

*Provide either explicit paths (`original_path` + `strategy_paths`) or a
`base_dir` directory tree. Explicit paths take precedence.

### Output

Directory: `<out_dir>/`.

- `fig1_distribution_panel.<png|pdf|svg>` — `top_n_dist` histogram+KDE overlays
  (original vs each strategy) for the most-affected columns.
- `fig2_imputed_values.<png|pdf|svg>` — filled values vs original observed
  distribution for the top-2 most-affected columns, annotated with 1-Wasserstein
  distance per strategy.
- `col_<column>_distribution.<png|pdf|svg>` — one distribution figure per column
  that has missing values (original vs each strategy). Numeric columns use a
  histogram + KDE overlay; categorical columns use per-category count bars ("NaN"
  shown as its own category). `<column>` is a filesystem-safe slug of the column
  name.
- `col_<column>_fidelity.<png|pdf|svg>` — one fidelity figure per numeric column
  that has missing values (filled values vs original observed distribution, with
  1-Wasserstein distance). Omitted for columns left un-imputed (e.g. skip_columns
  targets).
- `nan_summary.csv` — per-column before/after NaN counts.

API response: `nan_summary`, `n_cols_imputed`, `top_columns`, `strategies`,
`figures`.

### Examples

**Compare two strategies (explicit paths)**:
```
viz_impute_compare(original_path="<dataset>/features.csv",
                   strategy_paths={"median": "<dataset>/imputed_median/features.csv", "knn": "<dataset>/imputed_knn/features.csv"},
                   out_dir="<dataset>/imputation_viz")
```
→ Distribution panel (fig1) + fidelity panel (fig2) + nan_summary.csv.

**No strategies resolved**:
```
viz_impute_compare(original_path="<dataset>/features.csv", strategy_paths={})
```
→ `RuntimeError: No imputation strategies resolved...`
→ Cause: `strategy_paths` empty and no `base_dir` directory tree supplied.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `Provide original_path (explicit) or base_dir (directory tree).` | Neither supplied | Pass `original_path`+`strategy_paths` or a `base_dir` |
| `No imputation strategies resolved...` | `strategy_paths` empty and no `base_dir/imputed/<strategy>/features.csv` | Check the strategy CSV paths exist |


---

## imp_impute_mice

### Task

Read a feature table CSV and fill missing numeric values using Multiple
Imputation by Chained Equations (MICE) via the `miceforest` package, backed by
LightGBM chained-equation models. Each feature with missing values is modelled
as a function of the other features in a round-robin for `iterations` rounds,
repeated across `num_datasets` independently-seeded chains. This yields `m`
separate complete datasets so downstream modelling can pool estimates via
Rubin's rules instead of trusting one deterministic fill. Categorical columns
use mode imputation. Suitable when cross-column relationships are informative
and you want imputation uncertainty quantified.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Path to feature table CSV or directory containing `features.csv` |
| `out_dir` | path | 是 | Output directory |
| `num_datasets` | int | No (default `5`) | Number of independently-seeded imputed datasets `m`. Dataset 0 is written to `features.csv`; datasets 1..m-1 to `imputed_<i>.csv` |
| `iterations` | int | No (default `10`) | Number of MICE rounds (chained-equation passes) per dataset |
| `imputation_order` | str | No (default `"ascending"`) | Feature fill order: `"ascending"`, `"descending"`, `"roman"`, `"latin"` |
| `mean_match_candidates` | int | No (default `5`) | Donor candidates drawn for predictive-mean matching per imputed cell |
| `mean_match_strategy` | str | No (default `"normal"`) | Donor sampling strategy: `"normal"`, `"k_nearest"`, etc. |
| `random_state` | int | No (default `1412`) | Seed for reproducibility (all chains + LightGBM) |
| `skip_columns` | list/str | No (default `null`) | Columns to exclude from imputation **and** from use as predictors (e.g. prediction targets). Passed through unchanged. |

**Data structure - `data_path`**: CSV with header row, comma-separated. One row
per sample. Columns may be numeric (int/float) or categorical (string).
Identifier columns (`uniprot_id`, `SMILES`, `uid`, `smiles`, `uniprot`) are
automatically excluded from imputation.

`num_datasets` controls how many imputations Rubin's rules can average over;
`iterations` controls how thoroughly each chain converges. `mean_match_candidates`
regularises uncertainty when predicting each missing cell. `imputation_order`
changes the round-robin sequence (`"latin"` shuffles the order per chain to
reduce ordering bias). All stochastic behaviour is seeded by `random_state`, so
`complete_data(i)` is reproducible across runs. Columns in `skip_columns` are
neither imputed nor used as predictors by the chained models — essential to
avoid target leakage.

### Output

Directory: `<out_dir>/`.

- `<out_dir>/features.csv` - primary complete table = `complete_data(0)` (numeric
  MICE + mode-imputed categoricals + passthrough skipped/id columns).
- `<out_dir>/imputed_<i>.csv` - the additional `m-1` complete datasets (when
  `num_datasets > 1`), for Rubin's-rules pooling downstream.
- Per-column report (in the API response) records `method`, `nan_before`,
  `nan_after` for every column.

API response: `features_csv`, `method`, `params`, `n_datasets`, `dataset_csvs`,
`rows_in`, `rows_out`, `cols_in`, `cols_out`, `n_columns_imputed`,
`total_nan_before`, `total_nan_after`, `data_status`, `imputation_report`.

### Examples

**Normal usage - five imputed datasets**:
```
imp_impute_mice(data_path="<workspace>/<dataset>/engineered",
                out_dir="<workspace>/<dataset>/imputed_mice", num_datasets=5)
```
-> Writes features.csv (dataset 0) + imputed_1.csv ... imputed_4.csv.

**More iterations + shuffled order**:
```
imp_impute_mice(data_path="<workspace>/<dataset>/engineered",
                out_dir="<workspace>/<dataset>/imputed_mice", iterations=25,
                imputation_order="latin", random_state=42)
```
-> 25 MICE rounds per dataset, fill order shuffled per chain.

**Keep target out of imputation**:
```
imp_impute_mice(data_path="<workspace>/<dataset>/engineered",
                out_dir="<workspace>/<dataset>/imputed_mice",
                skip_columns=["logKb", "type"])
```
-> `logKb` and `type` are untouched (no imputation, no use as predictors).

**Invalid value**:
```
imp_impute_mice(data_path="<workspace>/<dataset>/engineered",
                out_dir="<workspace>/<dataset>/imputed_mice", num_datasets=0)
```
-> `ValueError: num_datasets must be >= 1`
-> Cause: at least one dataset is required.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `data_path not found` | Path or file missing | Verify path |
| `num_datasets must be >= 1` | Requested 0 datasets | Use `num_datasets >= 1` |
