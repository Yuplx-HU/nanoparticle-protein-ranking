# Visualization

Turns the covariate-shift analysis into publication-quality figures (PNG + PDF +
SVG, colorblind-safe Okabe-Ito palette, clean sans-serif typography). Three
endpoints — one per figure type a paper needs: a group-coloured embedding, a
per-feature attribution bar chart, and a cross-group learning curve.

## cs_viz_embedding

### Task

Encodes the feature table (one-hot categoricals + standardized numerics),
embeds it into 2-D with linear PCA or non-linear t-SNE, and renders a scatter
plot where each point is coloured by its group. t-SNE preserves local structure
and is the preferred choice for revealing group separation when PCA's first two
components capture only part of the variance; PCA is deterministic and cheaper
as a first look. Axes are unlabelled (embedding coordinates carry no physical
unit) and ticks are removed for a clean panel figure.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with the feature columns and `group_col`. |
| `group_col` | str | yes | Column used to colour the points. |
| `feature_cols` | CSV str | yes | Feature columns to embed. |
| `method` | str | no | `tsne` (default) or `pca`. |
| `out_dir` | path | no | Figure output directory. Default `output/figures`. |
| `random_state` | int | no | Seed (t-SNE init). Default `1412`. |

### Output

A dict: `method`, `group_col`, `n_rows`, and `figures` — a map of format
(`png` / `pdf` / `svg`) to the absolute saved path, named
`covshift_<method>_<group_col>.<fmt>`.

### Examples

Normal usage:
```
cs_viz_embedding(input_csv="<data>/rows.csv", group_col="paper",
                 feature_cols="zeta,size,ph,protein", method="tsne",
                 out_dir="<ws>/figs")
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: feature_cols is required` | empty `feature_cols` | pass features |
| `RuntimeError: covariate-shift not built` | used before `build()` | restart the gateway |

## cs_viz_attribution

### Task

Renders a horizontal bar chart of the per-feature single-feature
group-classification accuracy (from `cs_attribute`), sorted so the strongest
covariate-shift drivers sit on top. Numeric and categorical features are
coloured distinctly, a dashed vertical line marks the uninformative baseline
(the majority-group rate), and each bar is annotated with its value. This is
the figure that shows *which* features are group proxies.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with the feature columns and `group_col`. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns to rank. |
| `n_folds` | int | no | CV folds. Default `5`. |
| `out_dir` | path | no | Figure output directory. Default `output/figures`. |
| `random_state` | int | no | Seed. Default `1412`. |

### Output

A dict: `group_col`, `majority_baseline`, and `figures` (PNG/PDF/SVG map),
named `covshift_attribution_<group_col>.<fmt>`.

### Examples

Normal usage:
```
cs_viz_attribution(input_csv="<data>/rows.csv", group_col="paper",
                   feature_cols="protein,np_core,np_shape,surface,zeta,size,ph",
                   out_dir="<ws>/figs")
```

### Errors

Same table as `cs_viz_embedding`.

## cs_viz_learning_curve

### Task

Renders a line-and-error plot of the cross-group R2 versus the number of
training groups (from `cs_learning_curve`), with a dashed `R2 = 0` reference
and an optional target-R2 line. A flat or declining curve is the visual proof
that collecting more same-distribution groups does not improve cross-group
generalisation. Needs a numeric `target_col`.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with features + `target_col` + `group_col`. |
| `target_col` | str | yes | Numeric target column. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns. |
| `target_r2` | float | no | Optional reference line. Default `0.0` (hidden). |
| `n_repeats` | int | no | Random group-subsets per point. Default `20`. |
| `out_dir` | path | no | Figure output directory. Default `output/figures`. |
| `random_state` | int | no | Seed. Default `1412`. |

### Output

A dict: `target_col`, `group_col`, and `figures` (PNG/PDF/SVG map), named
`covshift_learning_<target_col>_<group_col>.<fmt>`.

### Examples

Normal usage:
```
cs_viz_learning_curve(input_csv="<data>/rows.csv", target_col="log_ka",
                      group_col="paper", feature_cols="zeta,size,ph,protein",
                      target_r2=0.0, out_dir="<ws>/figs")
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: target_col is required` | target column missing | pass a numeric target |
| `RuntimeError: covariate-shift not built` | used before `build()` | restart the gateway |