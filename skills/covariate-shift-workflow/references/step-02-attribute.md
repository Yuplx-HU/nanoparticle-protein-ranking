---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 2 — Attribute shift to features [AGENT]

Ranks which features drive the shift, measures the geometric overlap, and draws
the attribution chart. The agent concludes which features are group proxies
versus which are clean.

## Task

Compute the single-feature attribution and the kNN overlap, render the
attribution bar chart, then make the judgement call: name the top shift drivers
and the cleanest (near-baseline) features.

## Input

`<ws>/rows.csv` + `<group_col>` + `<feature_cols>`; the detect result from
Step 1.

## Output

Figures in `<ws>/figs` (PNG/PDF/SVG); a decision note.

## Procedure

```
cs_attribute(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>")
cs_overlap(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>", k=5)
cs_viz_attribution(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>", out_dir="<ws>/figs")
```

## Decision

Name the 1–3 strongest drivers (highest `group_accuracy`, ICC near 1) and the
clean features (accuracy near `majority_baseline`). State whether
`cross_group_neighbor_fraction` is near 0 (disjoint, severe) or near 1
(overlap, mild).

## Pass down

Top shift-driving features; clean features; the overlap fraction.