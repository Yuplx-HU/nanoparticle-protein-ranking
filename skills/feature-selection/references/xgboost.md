# XGBoost feature selection (Role 3 - ranking)

XGBoost importance ranking. Three importance flavours are offered - `gain`
(default), `cover`, and `weight` - each measuring a different dimension, so
they rank differently by design. This is a Role 3 ranking method.

## fs_xgboost

### Task

Trains a gradient-boosted tree model and returns every candidate feature ranked
by the requested importance type. The result answers "what does the boosted
ensemble weigh most" - useful when non-linear effects / interactions are
suspected, but its large parameter space makes it prone to overfitting on
small-n bio data, so keep `max_depth` modest.

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `X_path` | str | yes | - | candidate feature CSV (samples × features) |
| `y_path` | str | one-of | - | target CSV, single column |
| `target_col` | str | one-of | - | target column inside `X_path` |
| `feature_columns` | list/str | no | `None` | subset of columns to consider |
| `id_columns` | list/str | no | `None` | identifiers to exclude |
| `random_state` | int | no | `1412` | reproducibility seed |
| `standardize` | bool | no | `True` | z-score features for consistency; XGBoost is scale-invariant so this does not change the ranking |
| `plot` | bool | no | `True` | emit `<method>_ranking_bar` figure |
| `task` | str | no | `classification` | `classification` \| `regression` |
| `importance_type` | str | no | `gain` | `gain` \| `cover` \| `weight` |
| `n_estimators` | int | no | `300` | boosting rounds |
| `max_depth` | int | no | `4` | tree depth (keep modest on small n) |
| `learning_rate` | float | no | `0.1` | step size |
| `subsample` | float | no | `0.9` | row subsample ratio |
| `top_k` | int \| float | no | `None` | convenience cutoff on the ranking |
| `class_weight` | str / None | no | `None` | `balanced` recommended for imbalanced bio targets |

Data: one row per sample; identifier and non-numeric columns are dropped
automatically. Exactly one of `y_path` / `target_col` is required.

> Regularization knobs `reg_lambda`=1.0, `reg_alpha`=0.0, `colsample_bytree`=1.0,
> `min_child_weight`=1.0, `gamma`=0.0 keep xgboost defaults. `gain` / `cover` /
> `weight` rank differently by design (do not treat one as "more correct");
> small-n data: keep `max_depth` low (2-4) and `n_estimators` moderate to avoid
> overfitting. `top_k` overrides positive-importance selection. `standardize=True`
> (default) is harmless for scale-invariant trees.

### Output

- `ranking.csv` - `rank`, `feature`, `score` (= the chosen importance),
  `selected` (True where importance > 0).
- `selected.csv` - `rank, feature, score` of the positive-importance set.
- `summary.json` - `method`, `task`, `importance_type`, `n_estimators`,
  `max_depth`, `learning_rate`, `subsample`, `random_state`, `standardized`,
  `n_total_features`, `n_selected`, `top_features`,
  `ranking_ylabel` (`gain importance` / `cover importance` / `weight importance`),
  and a `caveat`.
- `<method>_ranking_bar.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Normal (gain importance, shallow trees):
```
fs_xgboost(X_path="X.csv", out_dir="out/xgb", target_col="label",
           task="classification", importance_type="gain", max_depth=4)
```

Error (classification labels not encoded - handled internally, but a missing
target still fails):
```
fs_xgboost(X_path="X.csv", out_dir="out/xgb")
# -> ValueError: provide exactly one of y_path or target_col
```
Root cause: no supervised target supplied. Pass `target_col` or `y_path`.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `provide exactly one of y_path or target_col` | neither target source given | supply `target_col` or `y_path` |
| `target_col '<c>' not in X columns` | wrong column name | check `X_path` headers |
| `X and y row counts differ (... vs ...)` | `y_path` row count != `X` rows | ensure aligned sample order |
| `unsupported table format: ...` | not .csv/.csv.gz/.xlsx | convert the input |
| `refusing to read the whole table (... > 1 GB)` | full load without `feature_columns` | pass `feature_columns` to load a subset |
| figure not generated | `plot=false` or matplotlib backend issue | set `plot=true`; Agg backend is forced |
| `top_k must be a number, got '...'` | non-numeric `top_k` when the value arrives as a string (e.g. from a text-form parameter) | pass an int or 0-1 float |
