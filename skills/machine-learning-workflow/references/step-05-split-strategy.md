---
required_skills: [bioai-skill-runtime, ml-task-builder]
---

# Step 6 — Recommend & confirm split strategy [HUMAN]

The second gated checkpoint. The split defines what "generalization" means for
this dataset, so the agent recommends a strategy with reasoning and the human
approves before any imputation or selection touches the data.

- **Task:** Recommend a train/test (± val) split strategy, get approval, then
  execute the split. The split must run **before** Step 7's imputation so no test
  statistic leaks.
- **Input:** `<ws>/03_expanded/integrated.csv` from Step 4; `target_column` +
  `task_type` from Step 2.
- **Output directory:** `<ws>/04_split/` — the partition.

  | Path | Contents |
  |---|---|
  | `<ws>/04_split/train.csv` | training partition (all modelling fit points use this) |
  | `<ws>/04_split/test.csv` | held-out test partition |
  | `<ws>/04_split/val.csv` | optional validation partition (omit if using CV in Step 9) |
  | `<ws>/04_split/split_summary.json` | strategy, ratio, seed, group key, per-partition sizes |

- **Procedure (agent recommends, then executes after approval):**
  1. Inspect the data shape and recommend one strategy with pros/cons:
     - **Random shuffle** — simplest; risks leaking correlated rows.
     - **Stratified** (classification) — preserves class ratios; use
       `ml-task-builder` `build_tasks`.
     - **Grouped / by-key** (e.g. by `doi`, by `patient_id`, by `batch`) —
       prevents rows from the same group spanning train/test; required when a
       group is the real generalization unit (cross-paper, cross-batch). This
       needs a thin glue script (§5) because `ml-task-builder` does not key on an
       arbitrary column; record the exact call.
  2. Recommend the ratio (e.g. 80/20, or 64/16/20 with val) and a seed; for
     small-n within-group splits use an integer quota `q = max(1, floor(n/6+0.5))`
     per group rather than a float `test_size` (a float ceiling can silently
     shrink train).
  3. **Ask the human to confirm** (see Questions), then execute the chosen split
     into `<ws>/04_split/`. Verify train/val/test are disjoint and their union
     equals the input.
- **Questions the agent MUST ask:**
  1. "I recommend a `<strategy>` split (`<ratio>`, seed `<s>`<, group key
     `<key>`>). Approve, or choose a different strategy / ratio / key?"
  2. "Do you want a separate validation partition, or rely on cross-validation
     inside Step 9 training?"
- **Pass down:** `<ws>/04_split/train.csv` (+ `test.csv`, `val.csv`) → Step 7.
