---
required_skills: [bioai-skill-runtime, traditional-ml-trainer, data-imputation, feature-generation]
---

# Step 9 — Train models (in-fold pipeline) [CODE]

Fit the approved model set with the approved HPO, inside a **leakage-safe
per-fold pipeline**: within every CV fold (and on the final train→test fit),
impute + construct + standardize on that fold's *train* partition only, then fit;
the fold's *test* partition is transformed by the same fitted pipeline. The same
`construct_spec.json` and `imputation_method` from earlier steps are reused, but
re-derived per fold so no test statistic leaks.

- **Task:** Train the approved models with HPO under the approved CV strategy,
  reporting metrics with variance.
- **Input:** `<ws>/04_split/train.csv` (+ `test.csv`, `val.csv`) from Step 5;
  selected column list from Step 7; signed-off training config from Step 8;
  `construct_spec.json` from Step 3; `imputation_method` from Step 6.
- **Output directory:** `<ws>/06_trained/<model>/` — one directory per model.

  | Path | Contents |
  |---|---|
  | `<ws>/06_trained/<model>/cv_results.json` | per-fold + aggregated metrics (mean ± std) |
  | `<ws>/06_trained/<model>/best_params.json` | HPO-winning hyperparameters |
  | `<ws>/06_trained/<model>/pipeline.joblib` | the fitted leakage-safe Pipeline (impute→construct→standardize→estimator) for inference |
  | `<ws>/06_trained/summary.json` | model × metric comparison table |

- **Procedure:** `traditional-ml-trainer` is an **in-process library** (import
  `create_estimator` / `create_searcher` / `create_searchers`); no server. The
  caller owns the leakage-safe Pipeline, so the training script wraps each
  estimator in a `ColumnTransformer` + `Pipeline` and, per fold:
  1. **Impute** — fit the Step 6 `imputation_method` (`median` | `knn` |
     `iterative`) on the fold-train feature columns only; transform fold-train and
     fold-test with that fitted imputer.
  2. **Construct** — call `feat_construct` with `spec_path=<ws>/02_screen/construct_spec.json`
     on the *imputed fold-train* to learn levels (one-hot categories, etc.);
     apply the same transform to fold-test. Levels come from fold-train, so an
     unseen test category maps to all-zero dummies (`handle_unknown="zero"` in the
     spec) — leakage-safe.
  3. **Standardize** — z-score the constructed features, fit on fold-train,
     transform fold-test.
  4. **Fit + search** — wrap the standardized block + `create_estimator(task_type,
     model_type, **fixed)` in a `Pipeline`; run `create_searcher(hpo, estimator,
     search_model_params, searcher_params)` over the CV splits.
  5. Record per-fold metrics; aggregate mean ± std. Persist `pipeline.joblib` and
     `best_params.json`.
  Repeat for every model in the Step 8 set; write `<ws>/06_trained/summary.json`.
- **Report:** the model × metric table (mean ± std over folds/seeds), which model
  wins per metric, and any HPO warnings (stalls, degenerate CV).
- **Pass down:** `<ws>/06_trained/` is the pipeline deliverable.
