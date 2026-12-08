---
required_skills: [bioai-skill-runtime, data-exploration]
---

# Step 1 — Data discovery & visualization [CODE]

## Role

A cheap, self-contained first look at the raw table before any modelling
decision. Step 1 profiles column types and missingness, judges whether missing
values are random or systematic (MCAR / MAR / MNAR), explores the numeric
distribution of each feature against the candidate target, and screens for
outliers. It only reads and plots — it writes no modelling input and never
modifies `<ws>/00_raw/raw.csv`. All compute is delegated to tool endpoints (see
`bioai-skill-runtime` §3 for the transport-neutral calling convention); this
step decides, aligns, and reports.

## Task

End-to-end discovery, split into five sub-stages so the agent and the person can
follow the data's shape rather than read a wall of text:

1. **Typing & missingness overview** — classify every column (numeric /
   string / mixed / empty) and see the first rows.
2. **Missingness pattern & predictability** — quantify per-column missing rate
   and whether missingness is predictable from other features (a MAR signal).
3. **Missing-mechanism diagnosis** — formal Little's MCAR test to separate
   MCAR from MAR / MNAR.
4. **Numeric distribution exploration** — distribution grids, correlation, and
   target-vs-feature views once a candidate target is known.
5.  **Outlier screening** — flag potential anomalies in numeric columns (IQR /
   3σ) and illegal labels in string columns.

## Input

`<ws>/00_raw/raw.csv` (or `.xlsx` / `.csv.gz`) — the untouched source table.
A candidate target column name may be supplied verbally by the user or carried
over from a prior peek; Step 2 formalizes the target.

## Output

Directory `<ws>/01_discovery/` — this step is the single source of truth for
this path. Files written:

| Path | Contents |
|---|---|
| `profile.json` | per-column type classification from `profile_types` |
| `missingness_predictability.csv` | per-column missing rate + MAR signal (AUC) from `missingness_matrix` |
| `littles_mcar.json` | Little's MCAR test result from `littles_mcar` |
| `outliers.csv` | per-feature outlier counts and examples (Step 1.5) |
| `figures/*.png` | type-consistency bar, distribution grids, correlation heatmap, target scatter, class balance, normality |

(Correlation / target figures are only produced once a candidate target column
is known; Step 2 may run first in practice and feed the column name back here.)

## Procedure

### 1.1 Column typing & missingness overview

Read the table shape and per-column typing with two endpoint calls:

- `preview_table(data_path="<ws>/00_raw/raw.csv", n_preview=5)` — column list,
  row count, and a few sample rows so column names and value formats can be
  eyeballed.
- `profile_types(data_path="<ws>/00_raw/raw.csv", out_dir="<ws>/01_discovery",
  plot=true, formats="png")` — classify each column as `numeric` /
  `string` / `mixed` / `empty`. The `summary` splits columns into those four
  groups; `columns[].string_value_distribution` reveals unit-suffixed numbers
  (`12 nm`, `value±std`), stray letters, or categorical labels hiding in
  supposedly numeric columns. The bar chart (`figure` → `type_bar`) plots the
  string-cell rate per column so dirty columns surface at a glance.

**Decision checkpoint**: an `empty` column (every cell blank) is fully-missing
at the type level → candidate for drop or flag. Mixed columns need a cleaning
rule before any numeric use.

### 1.2 Missingness pattern & predictability

`missingness_matrix(data_path="<ws>/00_raw/raw.csv", out_dir="<ws>/01_discovery",
compute_predictability=true)` builds the 0/1 missing-indicator matrix and, for
each `partial` column, fits a logistic model predicting its missingness from the
other numeric features. The returned `missingness_auc` is the shadow-matrix /
MAR signal:

- `≈ 0.5` → missingness looks random (MCAR cannot be ruled out on this evidence);
- `> 0.7` → missingness is predictable from other features (likely MAR or MNAR);
- `> 0.9` → strong, systematic missingness.

`missing_matrix.csv` (the indicator matrix) and `missingness_predictability.csv`
(the per-column AUC list) are written under `<ws>/01_discovery`.

### 1.3 Missing-mechanism diagnosis

`littles_mcar(data_path="<ws>/00_raw/raw.csv")` runs Little's MCAR test over the
partially-missing numeric columns. Result lands in `littles_mcar.json`:

- `significant=true` (p < 0.05) → **reject MCAR**, data are MAR or MNAR.
- `significant=false` → fails to reject MCAR — combined with §1.2's AUC this is
  the fuller read (a non-significant result does not *prove* MCAR).
- `per_variable_tests` compares, per partially-missing column, the mean of another
  variable between the observed and the missing subsets — a directional probe for
  which feature's missingness tracks another.

**Verdict to carry downstream**: state explicitly whether the table can be
treated as MCAR (simplest imputation defensible) or demands MAR-aware imputation
(e.g. MICE) in Steps 7 / 9.

### 1.4 Numeric distribution exploration

Once a candidate target column `<target>` is known (Step 2 may supply it), render
the inline Visualizer widgets plus, when needed, file figures under
`<ws>/01_discovery/figures`:

- `viz_distribution_grid` — per-feature histograms / density for the numeric
  predictors; surfaces skew, multimodality, and range.
- `viz_correlation` — masked lower-triangle correlation heatmap of numeric
  features (and with the target) to spot redundancy and leakage candidates.
- `viz_regression_scatter` / `viz_grouped_box` / `viz_balance_ratio` — target
  vs key features for a regression target; class balance for a classification
  target.
- `viz_normality_tests` — normality probes (Q–Q, skewness) for the numeric
  predictors of a regression target; informs whether to log / sqrt transform.

### 1.5 Outlier screening

No dedicated endpoint owns this; it is a local statistical pass (read-only). For
each **numeric** candidate-feature column:

- Compute median, IQR, mean, std from the raw column.
- Flag cells beyond **1.5 × IQR** (robust) and beyond **3σ** (Gaussian) as
  candidate outliers.
- For **string / mixed** columns, reuse `profile_types`'s
  `string_value_distribution` to catch illegal labels (`None`, stray symbols,
  out-of-range tokens) rather than numeric outliers.

Write `<ws>/01_discovery/outliers.csv` with one row per inspected column:
`column, dtype, n_total, n_iqr_outliers, n_3sigma_outliers, example_values`.
Relay the high-signal lines in the final reply (top outliers by count), since
the file is supplementary. Mark every affected cell as **report-only** — do not
move, rename, or delete anything unless the user explicitly confirms which ones.

## Pass down

- `columns` + `preview` from §1.1 — the column universe and value formats.
- `profile.json` + `missingness_predictability.csv` — type split, per-column
  missing rate, and MAR signal.
- `littles_mcar.json` — the MCAR verdict (carry to Step 3 / Step 7 imputation
  choice).
- `outliers.csv` — suspicious cells to verify before cleaning.
- The discovery figures — for the human to review in Steps 2 / 3.
