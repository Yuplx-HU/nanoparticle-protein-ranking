# Data Transformation — endpoint reference

## trans_outlier_report

| Param | Type | Default | Description |
|---|---|---|---|
| `data_path` | path | required | Input CSV (header row required) |
| `columns` | list | all numeric | Columns to test; string or list accepted |
| `iqr_k` | float | 1.5 | Tukey fence multiplier |
| `z_thresh` | float | 3.0 | Absolute Z-score flag threshold |
| `alpha` | float | 0.05 | Significance level for Shapiro/Grubbs |
| `out_dir` | path | "" | Output root; writes `tables/outlier_report.csv` and `figures/outlier_box.*` |
| `focus` | str | None | Column shown in the lower raw-scale fence panel (e.g. the target) |

Returns `{"table", "report", "n_rows", "figure", "params"}`. Each `report` row
has `column, n, n_missing, q1, q3, iqr, fence_low, fence_high, n_iqr_low,
n_iqr_high, n_iqr, pct_iqr, n_z, pct_z, shapiro_W, shapiro_p,
normal_at_alpha, grubbs_G, grubbs_p, n_grubbs`. Constant columns are marked
`status="insufficient_or_constant"`.

Decision guidance: IQR flags are distribution-free and drive the boxplot;
Grubbs tests one most-extreme value at a time under a normality assumption —
read its result only when Shapiro does not reject normality. An outlier flag is
a review signal, not an automatic deletion rule.

## trans_standardize

| Param | Type | Default | Description |
|---|---|---|---|
| `data_path` | path | required | Input CSV |
| `column` | str | required | Numeric column to transform |
| `methods` | str/list | `"minmax,zscore"` | Any subset of `minmax`, `zscore` |
| `out_dir` | path | "" | Writes `tables/<col>_standardized.csv`, `tables/<col>_standardize_summary.csv`, `figures/<col>_standardize.*` |

Returns `{"table", "summary", "summary_rows", "figure", "column", "methods"}`.
`summary_rows` includes the raw row plus one row per method with n/min/max/mean/std.
Min-max maps to [0,1]; z-score uses population std (ddof=0).

## trans_discretize

| Param | Type | Default | Description |
|---|---|---|---|
| `data_path` | path | required | Input CSV |
| `column` | str | required | Numeric column |
| `strategy` | str | `"equal_freq"` | `equal_width`, `equal_freq`, `custom` |
| `n_bins` | int | 5 | Number of bins (ignored for `custom`) |
| `edges` | list | None | Required for `custom`, ascending, >=2 values |
| `out_dir` | path | "" | Writes `tables/<col>_binned.csv`, `tables/<col>_bin_counts.csv`, `figures/<col>_bin_counts.*` |

Returns `{"table", "counts", "count_rows", "edges", "figure", "column", "strategy"}`.
`count_rows` has `bin, lower, upper, count, pct`; outer bins use ±inf for
equal-frequency strategy.

## Errors

- Missing `column` / non-numeric column → `ValueError` naming the column.
- `custom` without `edges` → `ValueError`.
- Unknown `strategy` or `methods` entry → `ValueError` with allowed values.
