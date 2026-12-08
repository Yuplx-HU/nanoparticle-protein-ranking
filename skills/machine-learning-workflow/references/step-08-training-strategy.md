---
required_skills: [bioai-skill-runtime, traditional-ml-trainer, data-imputation, feature-generation]
---

# Step 8 — Recommend & confirm training strategy [HUMAN]

The fourth gated checkpoint. Model training is the most expensive stage, so the
agent recommends the full training configuration and the human approves before
Step 9 runs.

- **Task:** Recommend model set, HPO strategy, per-fold imputation method, the
  feature set to train on, the cross-validation strategy, and the evaluation
  metrics; get approval.
- **Input:** `<ws>/05_selected/X_train_selected.csv` (selected columns) from Step 7;
  `target_column` + `task_type` from Step 2; `construct_spec.json` from Step 3;
  `imputation_method` from Step 6.
- **Output:** no files written. Signed-off training config, carried in conversation.
- **Procedure (agent recommends, then asks):**
  1. Recommend the **model set** — `traditional-ml-trainer` covers `rf`, `ert`,
     `svm`, `gbdt`, `xgb`, `lgb` + a `vote` ensemble via `create_estimator`.
  2. Recommend the **HPO strategy** — `random` / `grid` / `halving` / `bayes` /
     `optuna` / `bohb` via `create_searcher`. For small-n biomedical data prefer
     `optuna` or `bayes` with few trials to avoid overfit; fix `n_jobs=1` inside
     estimators (the trainer forces it).
  3. Recommend the **per-fold imputation method** for Step 9 — reuse the Step 6
     `imputation_method` (fit inside each fold's train) unless the training set
     warrants a different one.
  4. Recommend the **feature set** — the Step 7 consensus columns (the deliverable
     of feature selection). State explicitly if any construct columns are included.
  5. Recommend the **CV strategy** — e.g. `GroupKFold` by the same group key used
     in Step 5 (cross-paper / cross-batch generalization), or stratified/shuffle
     k-fold for the simpler case. This must match the generalization claim.
  6. Recommend the **metrics** — regression: `R2`, `MAE`, `RMSE`; classification:
     `accuracy`, `balanced_accuracy`, `macro-F1`, `ROC-AUC` (report mean ± std over
     seeds/folds — small-n variance is real).
  7. **Ask the questions below and wait.**
- **Questions the agent MUST ask:**
  1. "I recommend models `<models>`, HPO `<hpo>`, per-fold imputation
     `<imputation_method>`, feature set = Step 7 consensus (`<n>` cols), CV
     `<cv>`, metrics `<metrics>`. Approve, or change any of these?"
  2. "Should the CV group key match the Step 5 split key (so evaluation measures
     true cross-group generalization), or use plain k-fold?"
- **Pass down:** signed-off training config → Step 9.
