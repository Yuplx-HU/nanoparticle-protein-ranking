# Linear methods — LASSO, ElasticNet, regularization-compare

The three linear regularizers in this skill. They share one input contract
(see "Shared input contract" below) and differ only in what they compute:

- `fs_lasso` (Role 2 — screening): L1-penalized model; returns the sparse
  surviving set plus the glmnet-style three-panel figure (coefficient path,
  K-fold CV curve, SVM-RFE parallel check). It is the only endpoint that does
  dimensionality reduction; the others rank candidates already assumed relevant.
- `fs_elasticnet` (Role 3 — ranking): L1 + L2 penalized model; collinearity-
  tolerant ranking by |coefficient| (keeps correlated descriptor groups together,
  where pure LASSO would drop all but one).
- `fs_regularization_compare` (diagnostic view, **not** a selector): fits Ridge /
  Lasso / ElasticNet across a log-spaced alpha grid and plots each one's test
  performance vs log10(alpha) — the generalization "regularization path". It is
  the complement of `fs_lasso`'s coefficient path: instead of "which features
  enter as the penalty weakens", it answers "how much regularization (and which
  penalty) can the data tolerate before predictive performance collapses".

All three z-score the feature matrix by default (`standardize=True`); this is
mandatory for the scale-sensitive linear fits (LASSO, ElasticNet) and is also
applied by `fs_regularization_compare` for consistency.

## Shared input contract

**Common parameters** (same for all three endpoints):

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `X_path` | str | yes | - | candidate feature CSV (samples × features) |
| `y_path` | str | one-of | - | target CSV, single column |
| `target_col` | str | one-of | - | target column inside `X_path` |
| `feature_columns` | list/str | no | `None` | subset of columns to consider |
| `id_columns` | list/str | no | `None` | identifiers to exclude |
| `random_state` | int | no | `1412` | reproducibility seed |
| `standardize` | bool | no | `True` | z-score features before fitting (required for L1/L2) |
| `plot` | bool | no | `True` | emit the figure (png/pdf/svg) |

**Data structure (canonical — single source of truth).** `X_path` is a samples ×
features CSV; exactly one of `y_path` / `target_col` is required; identifier and
non-numeric columns are dropped automatically (one-hot categorical features
upstream before calling). For regression the target is coerced to numeric; for
classification labels are kept as-is.

**Shared errors** (apply to all three endpoints):

| Symptom | Cause | Action |
|---------|-------|--------|
| `provide exactly one of y_path or target_col` | neither target source given | supply `target_col` or `y_path` |
| `target_col '<c>' not in X columns` | wrong column name | check `X_path` headers |
| `X and y row counts differ (... vs ...)` | `y_path` row count != `X` rows | ensure aligned sample order |
| `unsupported table format: ...` | not .csv/.csv.gz/.xlsx | convert the input |
| `refusing to read the whole table (... > 1 GB)` | full load without `feature_columns` | pass `feature_columns` to load a subset |
| figure not generated | `plot=false` or matplotlib backend issue | set `plot=true`; Agg backend is forced |

---

## fs_lasso

### Task

Fits an L1-penalized linear model across a grid of regularisation strengths and
produces the glmnet-style three-panel figure used in biomarker papers:
- (A) **coefficient path** — x = −log(λ) (= log C), one curve per candidate
  feature; shows which features enter as λ weakens.
- (B) **K-fold CV curve** — Mean ± 1 SE of the CV score across the grid, with
  `lambda.min` (best score) and `lambda.1se` (sparsest λ within one SE of the
  best) marked by vertical lines.
- (C) **SVM-RFE parallel validation** — the same (sub)sample is run through
  LinearSVC/RFE; the top-K features are coloured green when LASSO(lambda.1se)
  also keeps them, giving an independent linear sanity check.

The endpoint also writes machine-readable artifacts (coefficient matrix, CV
curve, selected-set JSON) so the caller can build a consensus set or a compact
lambda.1se subset. It is Role 2 (screening); it does NOT rank like Role 3.

### Input

Inherits the **Shared input contract** above. Method-specific parameters:

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `task` | str | no | `classification` | `classification` \| `regression` |
| `cv_folds` | int | no | `5` | CV folds for lambda selection (5 is enough; 10 is slow) |
| `c_min` | float | no | `1e-3` | grid lower bound on C = 1/λ (strong-penalty start) |
| `c_max` | float | no | `31.62` | grid upper bound on C (≈10^1.5, the AUC plateau top) |
| `path_n` | int | no | `30` | number of λ points on the coefficient path |
| `cv_n` | int | no | `10` | number of λ points on the CV curve |
| `svm_rfe_top` | int | no | `20` | top-K features shown / overlapped in panel (C) |
| `subsample` | int \| float | no | `None` | random subsample; int = N rows, 0-1 = fraction (use on large tables to avoid liblinear stalling) |

> The SVM-RFE parallel panel (C) reuses the `svm_rfe_*` knobs of `fs_svm_rfe`
> (`svm_rfe_C`, `svm_rfe_class_weight`, `svm_rfe_kernel`, `svm_rfe_gamma`,
> `svm_rfe_degree`, `svm_rfe_max_iter`) so the two rank consistently.

**Parameter interactions / hard-won lessons (do NOT repeat the mistakes).**
- `c_max` defaults to ~31.62 (10^1.5), tuned for **classification AUC**
  plateaux. For classification the CV optimum usually lands inside this default
  grid, so the default is fine. **For regression MSE tasks (e.g. `logKb`, `hill`)
  the default is too narrow** — it truncates the CV curve mid-descent and *looks
  like* a collapse to the boundary (a grid artifact, not a real signal). **Do not
  treat `c_max=31.62` as always-right; let the agent try several C values and
  judge from the curves:** start at the default, then widen the upper bound (e.g.
  try `c_max=100`; if the CV optimum still hugs the boundary, try `500` or
  another larger value) and compare the resulting CV curves + `lambda.1se`
  selected counts. Pick the grid where the optimum C sits comfortably inside.
  **Guardrail:** the near-unpenalised regime (C ≳ 1000) can stall liblinear — if
  a sweep point stalls, drop that point and keep the widest C that still
  converges. The PC-Kb glue `04_select.py` automates this via `LASSO_CMAX_SWEEP`;
  see `feature-engineering-workflow` SKILL.md Step 12.
- `cv_folds=5` is the default; 10-fold is materially slower and widens nothing
  useful here.
- `LogisticRegressionCV.cv_results_` was **removed in sklearn ≥ 1.7**, so this
  endpoint runs CV manually via `cross_val_score` and computes the 1-SE band as
  `std(ddof=1) / sqrt(folds)` (glmnet convention). Do not call
  `lrcv.cv_results_` - it will AttributeError.
- Take −log(λ) far enough that `lambda.min` sits INSIDE the grid. For
  classification the default `c_max` already captures the plateau, so no extension
  is needed; for regression you usually must extend the upper bound (see the
  multi-try guidance above) to expose the true optimum.
- `subsample` is the right lever on large tables (e.g. 10000 rows): path + CV is
  O(grid × fits) and scales with rows.

### Output

- `lasso_coefs.csv` — `feature` (index) × `lam=..._C=...` columns, the full
  coefficient matrix across the path.
- `lasso_cv_curve.csv` — `C`, `lambda`, `mean_score`, `std_error` (1 SE),
  `cv_error` (1−AUC for classification, −neg_MSE for regression).
- `lasso_selected.json` — `c_path`, `lambda_min` / `lambda_1se`
  (`C`, `lambda`, `n_selected`, `selected` list), `svm_rfe_top`, and `overlap`
  (Jaccard + intersection count of SVM-RFE top-K vs LASSO(1se)).
- `summary.json` — self-describing: `method`, `task`, `cv_folds`, `lambda_min`,
  `lambda_1se`, `c_grid`, `subsample`, `standardized`, `n_total_features`,
  `svm_rfe_overlap`, `artifacts`, and a `caveat`.
- `lasso_tripanel.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Normal (classification, defaults — CV inside grid, 5-fold):
```
fs_lasso(X_path="X.csv", out_dir="out/lasso", target_col="label",
              task="classification")
```

Large table — subsample 10000 rows to keep liblinear fast:
```
fs_lasso(X_path="big_X.csv", out_dir="out/lp", target_col="y",
              subsample=10000, cv_folds=5)
```

Regression path:
```
fs_lasso(X_path="X.csv", out_dir="out/lp_reg", target_col="k",
              task="regression")
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| path stage stalls at weak-penalty end | `c_max` too large (liblinear stalls at high C) | back off the largest sweep point; pick the widest C that still converges (do not force the extreme) |

(The shared call failures — missing target, column/row mismatch, unsupported format, >1 GB guard, figure not generated — are listed in **Shared input contract** above.)

---

## fs_elasticnet

### Task

Fits an ElasticNet model and ranks features by the absolute fitted coefficient.
Regression uses `ElasticNetCV` (cross-validated alpha over a log grid; `l1_ratio`
fixed). Classification uses `SGDClassifier(loss="log_loss", penalty="elasticnet",
l1_ratio)` — the numerically stable ElasticNet logistic-regression — with the best
`alpha` chosen by `cross_val_score` over the same log `alpha`-grid used by the
regression branch (`alpha` IS the regularization strength here, not `1/C`).
Features whose coefficient is (numerically) non-zero are "selected"; the absolute
coefficient is the importance score. The endpoint is self-contained: it
standardizes the matrix, fits, writes the artifacts, and (when `plot=true`) emits
the ranking bar chart via the skill-local plotting module.

> **Why SGDClassifier and not LogisticRegression(saga)?** `saga` is the only
> `LogisticRegression` solver supporting the elasticnet penalty, but in this
> runtime it hard-crashes at the C level (a flaky OpenMP/BLAS race) — even a
> single call can kill the process with no traceback. `SGDClassifier` with
> `loss="log_loss"` + `penalty="elasticnet"` is a mathematically equivalent
> ElasticNet logistic-regression and is stable; it produces the same `|coef|`
> ranking used for selection.

### Input

Inherits the **Shared input contract** above. Method-specific parameters:

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `task` | str | no | `classification` | `classification` \| `regression` |
| `cv_folds` | int | no | `5` | CV folds for alpha (regression) / C (classification) selection |
| `alpha_min` | float | no | `1e-3` | grid lower bound on alpha (= 1/C) |
| `alpha_max` | float | no | `10.0` | grid upper bound on alpha (= 1/C) |
| `alpha_n` | int | no | `20` | number of alpha / C points on the log grid |
| `l1_ratio` | float | no | `0.5` | L1 vs L2 mix: 1.0 ~ LASSO, 0.0 ~ Ridge |
| `top_k` | int \| float | no | `None` | optional cutoff: keep top-k by score (>=1) or top fraction (<1) |

**Parameter interactions.**
- `l1_ratio` is the main interpretability knob. `1.0` recovers LASSO (sparse,
  hard feature drop) — use when you want a compact set. `0.0` recovers Ridge
  (dense, no selection). `0.5` (default) balances shrinkage and grouping.
- `alpha_min` / `alpha_max` / `alpha_n` set the search grid. For **both** regression
  and classification the endpoint picks `alpha` by CV over this same grid (`alpha`
  is the regularization strength for both `ElasticNetCV` and `SGDClassifier`), so
  widening `alpha_max` explores stronger regularization on both paths.
- `class_weight` is forced to `"balanced"` for classification (imbalanced targets);
  regression has no class weight. This matches the other ranking endpoints.
- `SGDClassifier` (classification) uses `max_iter=5000`, `tol=1e-4` — enough headroom
  for the PC-Kb scale. It is markedly more stable than the `saga` alternative; if a
  convergence warning appears, `standardize=True` (the default) is already the right
  fix.

### Output

- `ranking.csv` — `rank`, `feature`, `score` (= |coefficient|), `selected` (bool).
  Sorted by score descending.
- `selected.csv` — the non-zero-coefficient features (`rank`, `feature`, `score`).
- `summary.json` — self-describing: `method`, `task`, `l1_ratio`, `cv_folds`,
  `chosen` (selected alpha / C + CV score), `alpha_grid`, `class_weight`,
  `random_state`, `standardized`, `n_total_features`, `n_selected`, `top_features`,
  and a `caveat`.
- `elasticnet_ranking_bar.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Normal (classification, defaults — L1/L2 balanced, class-balanced):
```
fs_elasticnet(X_path="X.csv", out_dir="out/en", target_col="type",
              task="classification")
```

Regression with LASSO-leaning mix:
```
fs_elasticnet(X_path="X.csv", out_dir="out/en_reg", target_col="logKb",
              task="regression", l1_ratio=0.85)
```

Wide correlated grid — push L2 to keep descriptor groups together:
```
fs_elasticnet(X_path="X.csv", out_dir="out/en_grp", target_col="label",
              task="classification", l1_ratio=0.2)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `SGDClassifier` convergence warning | ill-conditioned column / too-small `alpha` | keep `standardize=True`; widen `alpha_max` |

(The shared call failures — missing target, column/row mismatch, unsupported format, >1 GB guard, figure not generated — are listed in **Shared input contract** above.)

---

## fs_regularization_compare

### Task

Fits Ridge, Lasso, and ElasticNet across a grid of alpha values and scores each on a
held-out test split (or by cross-validation when `test_size` is 0 / None). The
score is R^2 for regression and accuracy for classification. All three curves share
the same `log10(alpha)` x-axis so they are directly comparable. The best alpha per
regularizer is ringed on the plot and reported in `summary.json`.

- Regression: `Ridge(alpha)`, `Lasso(alpha)`, `ElasticNet(alpha, l1_ratio)`.
- Classification: `RidgeClassifier(alpha)`, `LogisticRegression(penalty="l1",
  solver="liblinear")` with `C = 1/alpha`, and `SGDClassifier(loss="log_loss",
  penalty="elasticnet", l1_ratio)` (the stable, saga-free elasticnet path also used
  by `fs_elasticnet`). alpha = 1/C where a C is expected, so the axis is shared.

This endpoint returns the same self-describing summary contract as the others, plus
a CSV of the curve and the figure — no ranking / selected set (it is a diagnostic,
not a selector).

### Input

Inherits the **Shared input contract** above. Method-specific parameters:

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `task` | str | no | `regression` | `regression` \| `classification` |
| `alpha_min` | float | no | `1e-4` | grid lower bound on alpha (weakest regularization) |
| `alpha_max` | float | no | `10.0` | grid upper bound on alpha (strongest regularization) |
| `alpha_n` | int | no | `30` | number of alpha points on the log grid |
| `l1_ratio` | float | no | `0.5` | ElasticNet L1 vs L2 mix (only affects the ElasticNet curve) |
| `cv_folds` | int | no | `5` | CV folds used when `test_size` is 0 / None |
| `test_size` | float | no | `0.25` | hold-out fraction for scoring; `0` / `None` switches to CV |

**Parameter interactions.**
- `alpha_min` / `alpha_max` / `alpha_n` set the search grid. Small alpha = weak
  regularization (model overfits / uses all coefficients); large alpha = strong
  regularization (coefficients shrink to zero, performance drops to baseline).
- `test_size=0.25` (default) gives a fast single hold-out curve; on small tables
  (e.g. PC-Kb's ~200 training rows) this is noisy — pass `test_size=0` to score by
  `cv_folds`-fold CV for a smoother, more stable curve.
- `l1_ratio` only shifts the ElasticNet curve; Ridge (L2) and Lasso (L1) are
  unaffected. Use it to see whether L1/L2 mixing helps for your data.
- For classification Lasso, `C = 1/alpha` is **clamped to [1e-2, 1e2]**: at
  `alpha_min=1e-4` the raw `C=1e4` makes `liblinear` hard-crash at the C level in
  this environment. The plotted `alpha` axis still spans the full grid; only the
  effective C is bounded so the curve stays computable.

### Output

- `regularization_compare.csv` — `alpha`, `log10_alpha`, `ridge`, `lasso`,
  `elasticnet` (the per-alpha test scores for the three regularizers).
- `summary.json` — self-describing: `method`, `task`, `l1_ratio`, `alpha_grid`,
  `scoring`, `split` (holdout vs CV), `best` (best alpha + score per regularizer),
  `random_state`, `standardized`, `caveat`.
- `regularization_compare.png` (+ `.pdf` / `.svg`) when `plot=true`.

### Examples

Regression (default hold-out split):
```
fs_regularization_compare(X_path="X.csv", out_dir="out/regcmp", target_col="logKb",
                          task="regression")
```

Classification, CV-scored for a stable curve on a small table:
```
fs_regularization_compare(X_path="X.csv", out_dir="out/regcmp_clf", target_col="type",
                          task="classification", test_size=0, cv_folds=5)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| all three curves flat at baseline | alpha grid too strong / labels degenerate | lower `alpha_min`; check the target has signal |

(The shared call failures — missing target, column/row mismatch, unsupported format, >1 GB guard, figure not generated — are listed in **Shared input contract** above.)
