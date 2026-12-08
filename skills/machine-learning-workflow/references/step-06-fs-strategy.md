---
required_skills: [bioai-skill-runtime, data-imputation, feature-selection]
---

# Step 6 — Recommend & confirm feature-selection strategy [HUMAN]

The third gated checkpoint. Feature selection fits statistics on the training
partition, so the agent recommends the imputation, selection, and standardization
algorithms up front and the human approves before Step 7 runs.

- **Task:** Recommend the imputation algorithm, the feature-selection algorithm
  set, and the standardization algorithm for Step 7; get approval.
- **Input:** `<ws>/04_split/train.csv` from Step 5; `target_column` + `task_type`
  from Step 2; `construct_spec.json` from Step 3.
- **Output:** no files written. Signed-off `imputation_method`,
  `selection_methods`, `standardize` policy, carried in conversation.
- **Procedure (agent recommends, then asks):**
  1. Inspect missingness in `train.csv` and recommend an imputation method
     (`median` | `knn` | `iterative`) — see `data-imputation`. Median is the safe
     default for small-n; iterative (model-based) captures correlation but risks
     overfitting when n is tiny.
  2. Recommend the selection method set — typically all four (`fs_lasso`,
     `fs_svm_rfe`, `fs_rf`, `fs_xgboost`) with a consensus vote, since no single
     method is reliable on small-n data. Note the task-adaptive knobs (e.g.
     `class_weight="balanced"` + `scorer="balanced_accuracy"` for imbalanced
     classification; widen `fs_lasso` `c_max` for regression — see Step 7).
  3. Recommend standardization — the `feature-selection` endpoints standardize
     internally (z-score), so simply confirm that internal standardization stays
     on; note it fits on `X_train` only (no test leakage).
  4. **Ask the questions below and wait.**
- **Questions the agent MUST ask:**
  1. "I recommend imputation `<imputation_method>`, selection methods
     `<selection_methods>`, with internal z-score standardization on train only.
     Approve, or change any of these?"
  2. "For a regression target, LASSO's default C grid can truncate mid-descent and
     fake a signal — do you want me to sweep `c_max` (wider grid) in Step 7, or
     keep the default? (For classification the default is fine.)"
- **Pass down:** `imputation_method` + `selection_methods` + standardization policy
  → Step 7.
