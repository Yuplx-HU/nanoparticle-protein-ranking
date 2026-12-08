---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 3 — Visualise the shift [CODE]

Draws the group-coloured 2-D embedding so the group separation can be inspected
by eye in the paper.

## Task

Embed the feature space into 2-D and render a scatter plot coloured by the
group. Prefer t-SNE (preserves local structure); run PCA additionally as a cheap
deterministic first look.

## Input

`<ws>/rows.csv` + `<group_col>` + `<feature_cols>`.

## Output

`covshift_tsne.{png,pdf,svg}` (and optionally `covshift_pca.{png,pdf,svg}`) in
`<ws>/figs`.

## Procedure

```
cs_viz_embedding(input_csv="<ws>/rows.csv", group_col="<group_col>", feature_cols="<feature_cols>", method="tsne", out_dir="<ws>/figs")
```

## Pass down

The saved t-SNE figure path(s).