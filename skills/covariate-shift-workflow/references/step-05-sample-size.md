---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 5 — Estimate sample-size threshold [CODE]

Turns the learning curve into a reachability estimate: how many groups would be
needed to hit a target cross-group R2, or whether it is unreachable by adding
same-distribution data alone.

## Task

Extrapolate the learning curve and report the verdict (`unreachable` / `flat` /
`reachable` / `beyond_500`) and, when reachable, the estimated group count.

## Input

`<ws>/rows.csv` + `<target_col>` + `<group_col>` + `<feature_cols>`; a
`<target_r2>` (default `0.0`).

## Output

No files written. The sample-size report dict.

## Procedure

```
cs_sample_size(input_csv="<ws>/rows.csv", target_col="<target_col>", group_col="<group_col>", feature_cols="<feature_cols>", target_r2="<target_r2>")
```

## Pass down

`verdict`, `estimated_groups_needed`, `best_cross_group_r2`, `log_n_slope`,
`note`.