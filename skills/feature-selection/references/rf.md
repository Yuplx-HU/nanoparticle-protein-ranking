# Random Forest feature selection (Role 3 - ranking)

Random Forest importance ranking. Two importance flavours are offered: Mean
Decrease Gini (MDG, the default) and permutation importance (MDA, unbiased but
slower). This is a Role 3 ranking method - it orders candidates by their
contribution to tree splits / accuracy, it does not perform screening.

## fs_rf

### Task

Trains a Random Forest and returns every candidate feature ranked by its
importance. With `importance_type=gini` (MDG) the score is the mean decrease in
Gini impurity when the feature is used to split; with `permutation` (MDA) the
score is the mean drop in model accuracy when the feature's values are shuffled.
The result answers "which features does the forest weigh most" - a different
dimension from LASSO or SVM-RFE, and one that is biased toward high-variance
features under MDG.

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `X_path` | str | yes | - | candidate feature CSV (samples × features) |
| `y_path` | str | one-of | - | target CSV, single column |
| `target_col` | str | one-of | - | target column inside `X_path` |
| `feature_columns` | list/str | no | `None` | subset of columns to consider |
| `id_columns` | list/str | no | `None` | identifiers to exclude |
| `random_state` | int | no | `1412` | forest reproducibility seed |
| `standardize` | bool | no | `True` | z-score features for consistency; RF is scale-invariant so this does not change the ranking |
| `plot` | bool | no | `True` | emit `<method>_ranking_bar` figure |
| `task` | str | no | `classification` | `classification` \| `regression` |
| `importance_type` | str | no | `gini` | `gini` (MDG) \| `permutation` (MDA) |
| `n_estimators` | int | no | `300` | number of trees |
| `top_k` | int \| float | no | `None` | convenience cutoff on the ranking |
| `class_weight` | str / None | no | `None` | `balanced` recommended for imbalanced bio targets |
| `max_depth` | int / None | no | `None` | tree depth cap (None = unlimited) |
| `n_repeats` | int | no | `5` | permutation repeats (only with `permutation`) |

Data: one row per sample; identifier and non-numeric columns are dropped
automatically. Exactly one of `y_path` / `target_col` is required.

> `min_samples_leaf` (1) and `max_features` (`sqrt`) keep sklearn defaults. MDG
> (default) is fast but over-weights high-variance features; `permutation` is
> unbiased but O(n_features × n_repeats) slower. `top_k` overrides the natural
> positive-importance selection. `standardize=True` (default) is harmless for
> scale-invariant trees.

### Output

- `ranking.csv` - `rank`, `feature`, `score` (= MDG or MDA), `selected` (True
  where importance > 0).
- `selected.csv` - `rank, feature, score` of the positive-importance set.
- `summary.json` - `method`, `task`, `importance_type`, `n_estimators`,
  `random_state`, `standardized`, `n_total_features`, `n_selected`,
  `top_features`, `ranking_ylabel` (`gini importance` / `permutation
  importance`), and a `caveat`.
- `<method>_ranking_bar.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Normal (permutation importance, unbiased ranking):
```
fs_rf(X_path="X.csv", out_dir="out/rf", target_col="label",
      task="classification", importance_type="permutation", n_estimators=500)
```

Error (non-numeric target not the issue; here a missing target):
```
fs_rf(X_path="X.csv", out_dir="out/rf")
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
