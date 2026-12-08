# Attribute

Ranks which features drive the covariate shift, using two complementary ideas:
single-feature group-classification (each feature alone, how well does it reveal
the group) and a kNN cross-group overlap (how separated the groups are in the
feature space). Together they answer "which feature distributions are the
group-specific ones" and "how disjoint are the groups overall".

## cs_attribute

### Task

For every feature, fits a single-feature group classifier and returns its
cross-validated accuracy. A feature whose accuracy sits far above the
`majority_baseline` (what an uninformative model scores by always predicting the
biggest group) is a strong covariate-shift driver. For categorical features it
also reports `avg_groups_per_level` and `singleton_levels` (how many levels occur
in a single group only — a strong sign of a group-specific encoding).

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with the feature columns and `group_col`. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns to attribute. |
| `n_folds` | int | no | CV folds. Default `5`. |
| `random_state` | int | no | Seed. Default `1412`. |

### Output

A dict: `group_col`, `majority_baseline`, and `features` (sorted by descending
`group_accuracy`; numeric entries carry `{feature, type, group_accuracy}`,
categorical entries additionally `avg_groups_per_level`, `singleton_levels`).

### Examples

Normal usage:
```
cs_attribute(input_csv="<data>/rows.csv", group_col="paper",
             feature_cols="protein_name,np_core,np_shape,surface_modification,zeta,size,ph")
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: feature_cols is required` | empty `feature_cols` | pass feature column names |
| `RuntimeError: covariate-shift not built` | used before `build()` | restart the gateway |

## cs_overlap

### Task

An intuitive, non-parametric shift measure. For each sample it finds its `k`
nearest neighbours in the transformed feature space and reports the mean
fraction that come from a *different* group. Near 0 means groups occupy disjoint
regions (severe shift); near 1 means feature distributions fully overlap across
groups (little shift); 0.5 is the natural reference. Unlike the discriminator it
is not fit to the label, so it reads as geometric overlap rather than
classification accuracy.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | yes | Table with the feature columns and `group_col`. |
| `group_col` | str | yes | Batch/domain id column. |
| `feature_cols` | CSV str | yes | Feature columns. |
| `k` | int | no | Neighbour count. Default `5`. |

### Output

A dict: `group_col`, `k`, `n_rows`, `cross_group_neighbor_fraction`, and an
`interpretation` string.

### Examples

Normal usage:
```
cs_overlap(input_csv="<data>/rows.csv", group_col="paper",
           feature_cols="zeta,size,ph,protein", k=5)
```

### Errors

Same table as `cs_attribute`.