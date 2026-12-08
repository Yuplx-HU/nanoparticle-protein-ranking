# SVM-RFE feature selection (Role 3 - ranking)

Recursive Feature Elimination wrapped around an SVM. Features are ranked by the
order in which they are eliminated: the least margin-relevant feature is dropped
first, so the elimination rank is a ranking of importance. This is a Role 3
ranking method - it orders candidates, it does not perform dimensionality
reduction on its own.

## fs_svm_rfe

### Task

Trains an SVM, recursively removes the least important feature, retrains, and
repeats until `n_features_to_select` remain. The full elimination order is
always returned (not just the final support set), so the caller can apply its
own cutoff. The result answers "what is the elimination order by the SVM
margin" - a different importance dimension from LASSO, RF, or XGBoost.

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `X_path` | str | yes | - | candidate feature CSV (samples × features) |
| `y_path` | str | one-of | - | target CSV, single column |
| `target_col` | str | one-of | - | target column inside `X_path` |
| `feature_columns` | list/str | no | `None` | subset of columns to consider |
| `id_columns` | list/str | no | `None` | identifiers to exclude |
| `random_state` | int | no | `1412` | SVM reproducibility seed |
| `standardize` | bool | no | `True` | z-score features before RFE; required so SVM margin weights are comparable across multi-scale features |
| `plot` | bool | no | `True` | emit `<method>_ranking_bar` figure |
| `task` | str | no | `classification` | `classification` \| `regression` |
| `kernel` | str | no | `linear` | `linear` (recommended) \| `rbf` \| ... |
| `n_features_to_select` | int | no | `X.shape[1] // 2` | RFE support-set size (full elimination order is always returned) |
| `step` | float \| int | no | `1` | features dropped per round (int >0, or (0,1) fraction) |
| `top_k` | int \| float | no | `None` | convenience cutoff on the ranking |
| `C` | float | no | `1.0` | SVM regularisation (single-C mode) |
| `c_max` | float | no | `None` | if set, sweep C in [c_min=0.01, c_max] of `c_n`=6 via RFECV and keep best-C |
| `class_weight` | str / None | no | `None` | `balanced` recommended for imbalanced bio targets |

**C-sweep (RFECV).** Set `c_max` to search a log C-grid [`c_min`=0.01, `c_max`]
of `c_n`=6 values, each fitted with RFECV (`cv`=5), and keep the C with the best
CV score - the SVM analog of `fs_lasso`'s `c_max` sweep, with a CV
score-vs-n_features process curve. Non-linear kernels add `gamma` (`scale`) /
`degree` (3); `max_iter`=5000 bounds convergence. `standardize=True` (default)
z-scores features so SVM margin weights are comparable across multi-scale
features - required here. `n_features_to_select` only sets the final support
size; the full elimination order is always in `ranking.csv`.

Data: one row per sample; identifier and non-numeric columns are dropped
automatically. Exactly one of `y_path` / `target_col` is required.

### Output

- `ranking.csv` - `rank`, `feature`, `score` (= `X.shape[1] - elimination_rank + 1`,
  higher = more important), `selected` (True for the RFE support set).
- `selected.csv` - `rank, feature, score` of the support set.
- `summary.json` - `method`, `task`, `kernel`, `n_features_to_select`, `step`,
  `random_state`, `standardized`, `n_total_features`, `n_selected`,
  `top_features`, `ranking_ylabel`, and a `caveat`.
- `<method>_ranking_bar.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Normal (linear kernel, default half-feature support set):
```
fs_svm_rfe(X_path="X.csv", out_dir="out/svm_rfe", target_col="label",
           task="classification", kernel="linear")
```

Error (bad `n_features_to_select`):
```
fs_svm_rfe(X_path="X.csv", out_dir="out/svm_rfe", target_col="label",
           n_features_to_select="five")
# -> ValueError: n_features_to_select must be an integer, got 'five'
```
Root cause: the value arrives as a string (e.g. from a text-form parameter) and cannot be coerced to an
int. Pass an integer.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `provide exactly one of y_path or target_col` | neither target source given | supply `target_col` or `y_path` |
| `target_col '<c>' not in X columns` | wrong column name | check `X_path` headers |
| `X and y row counts differ (... vs ...)` | `y_path` row count != `X` rows | ensure aligned sample order |
| `unsupported table format: ...` | not .csv/.csv.gz/.xlsx | convert the input |
| `refusing to read the whole table (... > 1 GB)` | full load without `feature_columns` | pass `feature_columns` to load a subset |
| figure not generated | `plot=false` or matplotlib backend issue | set `plot=true`; Agg backend is forced |
| `n_features_to_select must be an integer, got '...'` | non-numeric when the value arrives as a string (e.g. from a text-form parameter) | pass an int |
