---
required_skills: [bioai-skill-runtime, data-imputation, feature-generation, feature-selection]
---

# Step 7 — Execute feature selection on train [CODE]

Impute + construct + standardize on `X_train` **only**, then rank / select
predictors via `feature-selection` and merge the per-method rankings into a
consensus. This is the ML-prep step that consumes the train partition; it fits no
CV, so the selected subset is what Step 9 trains on. The same `imputation_method`
/ `construct_spec.json` / standardization flow is repeated per fold inside Step 9.

- **Task:** impute + construct + standardize `X_train`, run the four selectors,
  merge rankings into a consensus, and report the selected subset.
- **Input:** `<ws>/04_split/train.csv` from Step 5; `target_column` + `task_type`
  from Step 2; `construct_spec.json` from Step 3; `imputation_method` +
  `selection_methods` from Step 6.
- **Output directory:** `<ws>/05_selected/` — the selected feature subset + per-method artifacts.

  | Path | Contents |
  |---|---|
  | `<ws>/05_selected/X_train_selected.csv` | `X_train` reduced to the consensus-selected columns (post impute + construct) |
  | `<ws>/05_selected/selection/consensus_ranking.csv` | merged ranking across the methods |
  | `<ws>/05_selected/{lasso,svm_rfe,rf,xgboost}/` | per-method `ranking.csv`, `selected.csv`, `summary.json`, figures |
  | `<ws>/05_selected/selection/lasso_sweep/` | `sweep_summary.csv` + `verdict.txt` (regression only) |

- **Procedure:** all calls use `X_train` only — no `X_test` is touched here.
  1. **Impute** — call the chosen `data-imputation` endpoint on the train table
     (fit on train): `imp_impute_median` | `imp_impute_knn` | `imp_impute_model`
     with `data_path=<ws>/04_split/train.csv`, `out_dir=<ws>/05_selected/_imputed`.
     Keep only the feature columns (+ `target_column`); the imputer is fit on
     train, so it is itself leakage-safe.
  2. **Construct** — call `feat_construct` with
     `input_csv=<ws>/05_selected/_imputed/...`, `spec_path=<ws>/02_screen/construct_spec.json`,
     `out_dir=<ws>/05_selected/_constructed`. Levels (e.g. one-hot categories) are
     derived from this train table, so construction is leakage-safe for the train
     context. (Step 9 re-derives them per fold.)
  3. **Select** — for each method in `selection_methods` call the four
     `/fs_<method>` endpoints (`fs_lasso`, `fs_svm_rfe`, `fs_rf`, `fs_xgboost`)
     with `x_path=<ws>/05_selected/_constructed/...`, `target_col=<target_column>`,
     `task=<task_type>`, `out_dir=<ws>/05_selected`. The endpoints standardize
     internally (z-score, train-fit).
  4. **Consensus** — merge the four `ranking.csv` files into
     `selection/consensus_ranking.csv`: a feature survives if
     **`votes_top20 >= 2` OR `mean_rank <= 25`** (ranked in the top-20 by ≥2
     methods, or mean rank ≤ 25 across methods).
  5. **LASSO sweep (regression only)** — for a regression target, sweep
     `c_max` (e.g. `31.62 → 100 → 300 → 1000`) calling `fs_lasso` once per value,
     compare CV curves + `lambda.1se` counts. If the default keeps all features
     but a wider grid reveals a U-shaped optimum inside the grid, the default was a
     grid artifact — use the widened run. If `lambda.1se` keeps all features at
     every `c_max`, that is a genuine weak-signal case — rely on the
     svm_rfe/rf/xgboost consensus and do not trust LASSO's set. Write
     `selection/lasso_sweep/{sweep_summary.csv, verdict.txt}`.
  6. **Write** `<ws>/05_selected/X_train_selected.csv` using the consensus columns.
- **Agent-tunable knobs:** for imbalanced classification pass
  `class_weight="balanced"` to `fs_svm_rfe`/`fs_rf`/`fs_xgboost` and prefer
  `scorer="balanced_accuracy"` (or `f1`); for small-n / high-dim raise
  `fs_xgboost` `reg_lambda` and/or shrink `fs_rf` `max_depth`.
- **Report:** the consensus feature count, which methods contributed the most
  votes, and — for regression — whether the LASSO grid was widened and whether
  λ.1se indicated a genuine weak signal.
- **Pass down:** `<ws>/05_selected/X_train_selected.csv` (the column list = the
  training feature set) + per-method rankings → Step 8 / Step 9.
