---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 4 — Probe whether more data helps [CODE]

Measures whether cross-group prediction improves as more groups are added to
training, and draws the learning curve.

## Task

Run the cross-group learning curve on the numeric target, then render the
line-and-error figure with the `R2 = 0` reference line.

## Input

`<ws>/rows.csv` + `<target_col>` + `<group_col>` + `<feature_cols>`.

## Output

`covshift_learning_curve.{png,pdf,svg}` in `<ws>/figs`; the learning-curve
report.

## Procedure

```
cs_learning_curve(input_csv="<ws>/rows.csv", target_col="<target_col>", group_col="<group_col>", feature_cols="<feature_cols>")
cs_viz_learning_curve(input_csv="<ws>/rows.csv", target_col="<target_col>", group_col="<group_col>", feature_cols="<feature_cols>", target_r2=0.0, out_dir="<ws>/figs")
```

## Pass down

The `curve` (mean_r2 vs train_groups) and the reading that `mean_r2` is flat /
declining versus rising.