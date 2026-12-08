# ML Task Builder — task building endpoints

Split a cleaned feature table into per-target training tasks and list what was built. Two endpoints: `build_tasks` produces the split directories, `list_tasks` inventories them. The skill owns its split configuration (ratio, seed, task-group label) and stays decoupled from the upstream feature producer.

## build_tasks

### Task

Reads `features.csv` from a feature directory, then for every target supplied via the `targets` input produces one task directory `<output_root>/<task_group>__<target_name>/`. Inside, the feature columns are split into `X_train.csv` / `X_test.csv` and the target into `y_train.csv` / `y_test.csv`. Classification targets use a stratified split (preserving class ratios) when `stratify` is true, which is the default for classification; set `stratify: false` in a JSON target spec to fall back to a plain shuffled split. Regression targets always use a plain shuffled split. The split ratio, random seed, and target list are all this skill's own inputs, so re-running with the same seed is reproducible. Returns a summary of the built task directories.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `feature_dir` | str (path) | Yes | Directory with `features.csv` (ml_features contract). |
| `output_root` | str (path) | No | Root dir for task dirs. Default `output/tasks`. |
| `targets` | str (JSON/CSV) | Yes | Target spec — JSON `[{"name","column","type","stratify"}]` (each target **requires** `column` + `type`) or a comma-separated string of target column names (defaults all to `regression`). This is the builder's own input. |
| `test_size` | float | No | Test-split ratio in (0,1). Default `0.2`. |
| `random_state` | int | No | Split seed for reproducibility. Default `1412`. |
| `include_features` | str (CSV) | No | Restrict feature columns (comma-separated whitelist). Empty = all numeric + categorical features (inferred from CSV dtypes). |
| `task_group` | str | No | Grouping label in the output dir name `<task_group>__<target>`. Default `ml_tasks`. |

**Input contract — `ml_features` table (`feature_dir/features.csv`):**

A single wide CSV; the builder reads exactly `features.csv` from `feature_dir`.

```
features.csv   ← one row per sample; columns = features + target(s) [+ identifier columns]
```

- **Rows:** one row = one sample. No index column is expected or consumed; the
  row order is the split order (reproducible under `random_state`).
- **Columns — three roles:**
  - *Target columns* — named explicitly in the `targets` input (by `column`).
    Each must exist in `features.csv`, or the build raises `ValueError`.
  - *Feature columns* — every remaining column **except** identifiers (below).
    Their role (numeric vs categorical) is inferred from the **CSV dtype**:
    - `object` / `category` / `bool` dtype  -> **categorical** feature
    - numeric dtype (`int` / `float`)        -> **numeric** feature
    A numeric value written as text (object dtype) is therefore treated as
    *categorical* — the producer must write numeric features with a numeric dtype.
  - *Identifier columns* — `uniprot_id`, `SMILES`, `uid`, `smiles`, `uniprot`
    (exact, case-sensitive). These are **auto-excluded** from the feature set
    and never trained on, even if not listed as targets.
- **Cleanliness:** the table must be complete (no missing cells) and already
  imputed / feature-engineered — the builder does **not** impute or transform.
- **Self-contained:** `feature_dir` is the only data input; targets, split ratio
  and seed all come from this skill's own parameters, never from `features.csv`
  metadata.

The target list comes from the `targets` input. Each target **requires** `column` and `type` (`regression` | `classification`) — in JSON form `type` must be stated explicitly (the comma-separated shorthand defaults every target to `regression`). `name` defaults to `column`, and `stratify` defaults to `type == "classification"`. Feature columns are inferred from `features.csv` dtypes (excluding target and identifier columns); `include_features` narrows them further (default: all).

**Parameter interactions:**

- `include_features` narrows the feature columns kept in every task (e.g. a SHAP-reduced subset for re-training). Unknown names raise `ValueError`.
- `test_size` + `random_state` are this skill's own; they are NOT read from any upstream context.

### Output

For each target, a task directory:

```
<output_root>/<task_group>__<target_name>/
  task.json     ← {task_group, task_name, task_type, target_col,
                    numeric_feature_names, categorical_feature_names,
                    data_status:"imputed+feature_engineered+split"}
  X_train.csv   X_test.csv   ← feature matrices (no target column)
  y_train.csv   y_test.csv   ← single target column named after target_col
```

The endpoint returns a summary dict: `built[]` (task dir paths), `n_built`, `feature_dir`, `output_root`, `task_group`.

### Examples

Normal usage — build all targets with defaults:

```
build_tasks(feature_dir="data/features", output_root="data/tasks")
```

Builds `data/tasks/ml_tasks__<target>` for every target supplied via `targets`, 80/20 shuffled split, seed 1412.

Reduced-feature re-training — restrict columns and label:

```
build_tasks(feature_dir="data/features", output_root="data/tasks_reduced",
            include_features="mol_MolWt,prot_emb_0,prot_emb_1",
            task_group="reduced")
```

Produces `data/tasks_reduced/reduced__<target>` keeping only the three named features.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `FileNotFoundError: features.csv not found` | `feature_dir` wrong or not an ml_features dir | Point `feature_dir` at the directory containing `features.csv`. |
| `ValueError: targets must be provided (...)` | No `targets` input supplied | Pass `targets` as JSON or a comma-separated column list. |
| `ValueError: target '<x>' type must be 'regression'|'classification'` | Bad `type` in the `targets` input | Fix `targets[].type`. |
| `ValueError: target spec missing 'column'` | A `targets` entry has no `column` | Add `column` to each target spec. |
| `ValueError: target spec missing 'type'` | A `targets` JSON entry has no `type` | Add `type` (`regression`/`classification`) to each target spec, or use the comma form (defaults to regression). |
| `ValueError: include_features not present in feature set: [...]` | Whitelist names unknown | Use only column names present in `features.csv`. |
| `ValueError: Feature columns not found in features.csv: [...]` | Feature names missing from the table | Re-run the feature producer; do not rename columns between producer and builder. |
| `ValueError: Target columns not found in features.csv: [...]` | Target column absent | Verify the `targets` input `column` matches `features.csv` headers. |

## list_tasks

### Task

Scans `output_root` for every subdirectory that contains a `task.json` and returns an inventory: task dir path, name, type, target column, and feature counts. Use it to confirm what `build_tasks` produced before handing tasks to `traditional-ml-trainer`.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `output_root` | str (path) | No | Root dir to scan. Default `output/tasks`. |

### Output

A list of dicts, one per found task: `task_dir`, `task_name`, `task_type`, `target_col`, `n_numeric`, `n_categorical`.

### Examples

List everything built under the default root:

```
list_tasks()
```

Returns `[]` if `output_root` does not exist.

### Errors

No errors are raised; a missing or empty `output_root` returns an empty list.
