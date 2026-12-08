---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 1 — Detect covariate shift [CODE]

Determines whether covariate shift is present by asking whether the feature
values are interchangeable with the group label.

## Task

Run the domain discriminator across the feature set and the per-feature ICC
decomposition, then record the verdict and severity so the later steps can
build on them.

## Input

`<ws>/rows.csv` (produced by the data-prep stage) + `<group_col>` +
`<feature_cols>` (comma-separated).

## Output

No files written. Two report dicts (detect + icc) held in the run record.

## Procedure

```
cs_detect(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>")
cs_icc(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>")
```

## Pass down

`group_accuracy`, `majority_baseline`, `shift_ratio`, `verdict` (detect);
`features` with `icc` and `tag` (icc); the `categorical_features` /
`numeric_features` splits.