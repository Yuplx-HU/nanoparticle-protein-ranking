# Data value

Decides whether collecting more samples will actually close the covariate-shift
gap. Two endpoints: a cross-group learning curve (does cross-group prediction
improve as more groups are added to training?) and a sample-size threshold
estimate (how many groups would be needed to hit a target cross-group R2, or
whether it is unreachable by adding same-distribution data alone).

## cs_learning_curve

### Task

For several training-group counts it repeatedly samples that many groups as the
training set, trains a model on them, and scores cross-group R2 on the held-out
groups. If the mean R2 stays flat or becomes *more* negative as the number of
training groups grows, then adding more same-distribution groups does not help —
the shift is structural. Requires a numeric `target_col` (the label whose
cross-group generalisation is being probed).

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with feature columns + `target_col` + `group_col`. |
| `target_col` | str | yes | Numeric column whose cross-group R2 is scored. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns. |
| `n_repeats` | int | no | Random group-subsets per point. Default `20`. |
| `random_state` | int | no | Seed. Default `1412`. |

### Output

A dict: `target_col`, `group_col`, `total_groups`, and `curve` — a list of
`{train_groups, heldout_groups, mean_r2, std_r2}` ordered by `train_groups`.

### Examples

Normal usage:
```
cs_learning_curve(input_csv="<data>/rows.csv", target_col="log_kb",
                  group_col="paper", feature_cols="zeta,size,ph,protein")
```

Error case — `target_col` omitted:
```
cs_learning_curve(input_csv="<data>/rows.csv", group_col="paper", feature_cols="zeta,size")
```
Root cause: without a target, there is nothing to score cross-group R2 on.
Pass the numeric target column.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: target_col is required` | target column missing | pass a numeric target column |
| `ValueError: feature_cols is required` | empty `feature_cols` | pass features |
| `RuntimeError: covariate-shift not built` | used before `build()` | restart the gateway |

## cs_sample_size

### Task

Extrapolates the learning curve to estimate how many groups would be needed to
reach a target cross-group R2. If the curve is flat or declining (log-slope ≤ 0)
and the best observed R2 is already below `target_r2`, it reports
`verdict = "unreachable"`: more same-distribution samples will not close the
gap — the fix is decoupling features from the group (within-group feature
variation) or switching to a group-robust target. Otherwise it returns an
extrapolated `estimated_groups_needed` and a `beyond_500` flag for values
exceeding a 500-group budget.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with features + `target_col` + `group_col`. |
| `target_col` | str | yes | Numeric target column. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns. |
| `target_r2` | float | no | Desired cross-group R2. Default `0.0`. |
| `n_repeats` | int | no | Random group-subsets per curve point. Default `20`. |
| `random_state` | int | no | Seed. Default `1412`. |

### Output

A dict: `target_col`, `group_col`, `current_groups`, `best_cross_group_r2`,
`log_n_slope`, `target_r2`, `verdict`
(`unreachable` / `flat` / `reachable` / `beyond_500`),
`estimated_groups_needed` (or null), and `note`.

### Examples

Normal usage:
```
cs_sample_size(input_csv="<data>/rows.csv", target_col="log_kb",
               group_col="paper", feature_cols="zeta,size,ph,protein", target_r2=0.0)
```

### Errors

Same table as `cs_learning_curve`.