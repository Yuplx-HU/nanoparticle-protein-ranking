# Detect

Quantifies whether covariate shift is present: a domain discriminator that asks
"can the feature values predict the group label?", plus a per-feature ICC that
decomposes the shift into which numeric feature is a group proxy.

## cs_detect

### Task

Fits a group classifier (RandomForest over a one-hot categorical + standardized
numeric design matrix) and reports its cross-validated accuracy against the
group label. If features are nearly interchangeable with the group label, the
accuracy will far exceed both the 1/n_groups chance rate and the majority-group
baseline, which is the signature of covariate shift. Returns a normalised
`shift_ratio` (excess accuracy beyond the majority baseline) and a verdict.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with at least the feature columns and `group_col`. |
| `group_col` | str | yes | Batch/domain id column (e.g. paper, dataset, site). |
| `feature_cols` | CSV str | yes | Comma-separated feature column names. |
| `n_folds` | int | no | CV folds for the discriminator. Default `5`. |
| `random_state` | int | no | Seed. Default `1412`. |

**Data structure** — one row per sample. Feature columns may be categorical
(object/string) or numeric; both are encoded automatically. Rows with a missing
`group_col` are dropped.

### Output

Returns a dict: `group_col`, `n_groups`, `n_rows`, `n_features`,
`categorical_features`, `numeric_features`, `group_accuracy`, `chance`,
`majority_baseline`, `shift_ratio` (accuracy excess normalised to [0,1]),
`verdict` (`strong` / `moderate` / `weak`), and an `interpretation` string.

### Examples

Normal usage:
```
cs_detect(input_csv="<data>/rows.csv", group_col="paper", feature_cols="zeta,size,ph,protein")
```

Error case — the caller forgot a feature column and passed only the group:
```
cs_detect(input_csv="<data>/rows.csv", group_col="paper", feature_cols="paper")
```
Root cause: `paper` is the group label, not a feature; every row is uniquely
labelled so accuracy is spuriously perfect. Pass actual feature columns instead.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: feature_cols is required` | empty/missing `feature_cols` | pass a comma-separated list of feature columns |
| `ValueError: unsupported table format` | unsupported file extension | use `.csv` / `.csv.gz` / `.xlsx` / `.xls` |
| `RuntimeError: covariate-shift not built` | server used before `build()` | restart the gateway so `build()` runs |

## cs_icc

### Task

For each numeric feature, reports the ICC — the fraction of that feature's
variance explained by the group label (an OLS `R^2` of feature ~ one-hot group
with intercept). ICC near 1 means the feature is (nearly) constant inside each
group and therefore a pure group proxy with no within-group signal; ICC near 0
means it varies almost entirely within groups. Categorical features are skipped
and listed in `skipped_categorical_features`.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with the feature columns and `group_col`. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns; numeric ones get an ICC, categorical ones are skipped. |

### Output

Returns a dict: `group_col`, `skipped_categorical_features`, and `features`
(a list, sorted descending by ICC, each entry `{feature, icc, n, tag}` where
tag is `pure_group_proxy` (icc ≥ 0.95), `mostly_group` (≥ 0.6), or
`within_group`).

### Examples

Normal usage:
```
cs_icc(input_csv="<data>/rows.csv", group_col="paper", feature_cols="zeta,size,ionic_strength,ph")
```

### Errors

Same table as `cs_detect`.