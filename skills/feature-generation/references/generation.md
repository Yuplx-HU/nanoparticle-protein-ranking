# Feature Generation

Compute numeric features from biological identifiers so a raw table becomes an
`ml_features`-shaped feature matrix. Three **independent endpoints** each run one
feature-generation method and write their own `features.csv`:

- **`feat_generate_protein`** — derive ~47 protein physicochemical scalars from a
  UniProt ID (resolved through the UniProt REST API, cached locally).
- **`feat_generate_molecule`** — derive ~45 RDKit 2D descriptors (optionally 3D)
  from a SMILES string.
- **`feat_generate_embeddings`** — append high-dimensional ESM sequence embeddings
  from a UniProt ID.

Each endpoint is a single-point tool: it computes exactly one method, never
another. To build a table that combines several methods, run the relevant
endpoints into **separate `out_dir`s** and merge the resulting `features.csv`
  files (a workflow skill can orchestrate this). Identifier columns are never
  treated as features; all other input columns pass through into the output table.
  Every call delivers a single self-describing `features.csv`; the header and column
  dtypes are the contract.

---

## feat_generate_protein

### Task

Reads a cleaned input CSV that contains a `uniprot_col` of UniProt IDs and
computes **protein physicochemical features only**, writing `features.csv`. Unresolvable IDs are collected and (by default) removed from the
output. Other methods (molecule / embeddings) are never touched by this endpoint.
The call returns a summary dict describing what was written.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | str (path) | Yes | Path to the input CSV. Must contain `uniprot_col`. |
| `out_dir` | str (path) | Yes | Directory where `features.csv` is written (created if missing). |
| `uniprot_col` | str | No | Column holding UniProt IDs. Default `uniprot_id`. |
| `include_features` | str (CSV) | No | Restrict to these feature names; empty = all. Names from `feat_list_features` (`protein_feature_names`). |
| `exclude_features` | str (CSV) | No | Drop these columns from the feature table (leakage-prone outcome columns). Never drops identifier columns. |
| `use_feature_cache` | bool | No | Reuse cached per-UniProt descriptors. Default `true`. |
| `drop_missing` | bool | No | Drop rows whose UniProt ID could not be resolved. Default `true`. |
| `sequence_timeout` | int | No | Per-request UniProt API timeout (seconds). Default `30`. |
| `cache_dir` | str | No | Directory for sequence/feature caches. Default `<out_dir>/_sequence_cache`. |

**Data structure** — Input table: one row per sample; `uniprot_col` holds UniProt
IDs; other numeric/object columns pass through. Output `features.csv`: same rows
(minus dropped), original columns + computed protein feature columns; identifier
  columns are retained. `features.csv` is
  self-describing via its header and column dtypes.

**Parameter interactions**

- Requires `biopython` + `gor4`; if absent the endpoint fails only when a protein
  feature is actually requested (it is, by definition, for this endpoint).
- `exclude_features` columns are **removed**, not skipped. Identifier
  columns are never removed even if listed.
- Descriptor caching is **per-UniProt ID**, not per file: the same ID in different
  rows reuses its descriptors.
- `drop_missing=true` deletes rows whose UniProt ID failed to resolve; set it
  `false` to inspect which IDs were dropped (see `dropped_protein_ids`).

### Output

- `features.csv` — wide table (UTF-8, header row, no index) with protein features.
- Return value — summary dict: `feature_dir`, `features_csv`,
  `n_samples`, `n_features`, `n_numeric_features`,
  `n_categorical_features`, `physicochemical_feature_columns`,
  `esm_feature_columns` (empty), `data_status`, `dropped_protein_ids`,
  `dropped_molecule_smiles` (empty).

### Examples

Normal — protein features only:
```
feat_generate_protein(input_csv="<data_dir>/proteins.csv",
                      out_dir="<data_dir>/feat_protein", uniprot_col="uniprot_id")
```
Writes `<data_dir>/feat_protein/features.csv` with the ~47 protein
scalars; `esm_feature_columns` is empty.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: Input table is empty: <path>` | `input_csv` is a 0-row file | Verify the input CSV actually has data rows. |
| `RuntimeError: No features computed` | `uniprot_col` missing, or all IDs fail to resolve | Confirm the column name and that IDs are valid; set `drop_missing=false` to see which were dropped. |
| `ModuleNotFoundError: biopython` / `gor4` | optional heavy lib not installed | Install the missing lib. |
| UniProt API timeout | network issue or rate limit | Sequences are cached locally; re-run hits the cache. |

---

## feat_generate_molecule

### Task

Reads a cleaned input CSV that contains a `smiles_col` of SMILES strings and
computes **molecule RDKit descriptors only**, writing `features.csv`. Undecodeable SMILES are collected and (by default) removed. The
protein / embedding methods are never touched by this endpoint.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | str (path) | Yes | Path to the input CSV. Must contain `smiles_col`. |
| `out_dir` | str (path) | Yes | Directory where `features.csv` is written (created if missing). |
| `smiles_col` | str | No | Column holding SMILES. Default `SMILES`. |
| `use_3d` | bool | No | Also compute RDKit 3D descriptors (heavier, requires a 3D-coordinate step). Default `false`. |
| `include_features` | str (CSV) | No | Restrict to these feature names; empty = all. Names from `feat_list_features` (`molecule_2d_feature_names`). |
| `exclude_features` | str (CSV) | No | Drop these columns from the feature table (leakage-prone outcome columns). Never drops identifier columns. |
| `use_feature_cache` | bool | No | Reuse cached per-SMILES descriptors. Default `true`. |
| `drop_missing` | bool | No | Drop rows whose SMILES could not be decoded. Default `true`. |
| `random_state` | int | No | Seed for the 3D-coordinate step. Default `1412`. |
| `cache_dir` | str | No | Directory for descriptor caches. Default `<out_dir>/_sequence_cache`. |

**Data structure** — Same shape as `feat_generate_protein`, but computed columns
are molecule descriptors.

**Parameter interactions**

- Requires `rdkit`; if absent the endpoint fails when a molecule feature is
  requested (it always is, for this endpoint).
- `use_3d=true` adds the `molecule_3d_feature_names` group; it is deterministic
  given `random_state`.
- Descriptor caching is **per-SMILES**, so the same SMILES in different rows
  reuses its descriptors.

### Output

- `features.csv` — wide table with molecule descriptors (`use_3d` adds 3D cols).
- Return value — summary dict as above; `physicochemical_feature_columns`
  populated (protein + molecule descriptors), `esm_feature_columns` empty,
  `dropped_molecule_smiles` lists dropped SMILES.

### Examples

Normal — 2D descriptors only:
```
feat_generate_molecule(input_csv="<data_dir>/mols.csv",
                       out_dir="<data_dir>/feat_mol", smiles_col="SMILES")
```
Writes `<data_dir>/feat_mol/features.csv` with ~45 RDKit 2D
descriptors.

Normal — with 3D descriptors:
```
feat_generate_molecule(input_csv="<data_dir>/mols.csv",
                       out_dir="<data_dir>/feat_mol", use_3d=True)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: Input table is empty: <path>` | `input_csv` is a 0-row file | Verify the input CSV actually has data rows. |
| `RuntimeError: No features computed` | `smiles_col` missing, or all SMILES fail to decode | Confirm the column name and that SMILES are valid. |
| `ModuleNotFoundError: rdkit` | optional heavy lib not installed | Install `rdkit`. |

---

## feat_generate_embeddings

### Task

Reads a cleaned input CSV that contains a `uniprot_col` of UniProt IDs and
computes **ESM sequence embeddings only**, writing `features.csv`.
This endpoint does **not** compute protein scalar features or molecule
descriptors; the embeddings are derived from the protein sequence directly.
Unresolvable IDs are collected and (by default) removed.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | str (path) | Yes | Path to the input CSV. Must contain `uniprot_col`. |
| `out_dir` | str (path) | Yes | Directory where `features.csv` is written (created if missing). |
| `uniprot_col` | str | No | Column holding UniProt IDs. Default `uniprot_id`. |
| `embedding_model` | str | No | ESM model name. Default `esm2_t6_8M_UR50D`. |
| `embedding_level` | str | No | `sequence` (one vector per protein) or `residue` (per-residue). Default `sequence`. |
| `embedding_device` | str | No | `cpu` / `cuda`. Default `cpu`. |
| `use_feature_cache` | bool | No | Reuse cached per-UniProt embeddings. Default `true`. |
| `drop_missing` | bool | No | Drop rows whose UniProt ID could not be resolved. Default `true`. |
| `sequence_timeout` | int | No | Per-request UniProt API timeout (seconds). Default `30`. |
| `cache_dir` | str | No | Directory for sequence/embedding caches. Default `<out_dir>/_sequence_cache`. |

**Data structure** — Same shape as `feat_generate_protein`, but the computed
columns are a high-dimensional embedding block (`prot_emb_0`, `prot_emb_1`, ...).

**Parameter interactions**

- Requires the `esm` model to be available; this is heavy compute, always on for
  this dedicated endpoint.
- `embedding_level=residue` yields many per-residue vectors that are flattened
  into the wide table; prefer `sequence` for a single fixed-width vector.
- Caching is **per-UniProt ID** at the embedding level.

### Output

- `features.csv` — wide table with the embedding block appended.
- Return value — summary dict as above; the embedding columns appear under
  `esm_feature_columns` in the summary, `dropped_protein_ids` lists dropped IDs.

### Examples

Normal — sequence-level ESM embeddings:
```
feat_generate_embeddings(input_csv="<data_dir>/proteins.csv",
                         out_dir="<data_dir>/feat_emb", uniprot_col="uniprot_id")
```
Writes `<data_dir>/feat_emb/features.csv` with the high-dimensional
embedding block.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `ValueError: Input table is empty: <path>` | `input_csv` is a 0-row file | Verify the input CSV actually has data rows. |
| `RuntimeError: No features computed` | `uniprot_col` missing, or all IDs fail to resolve | Confirm the column name and that IDs are valid. |
| ESM model unavailable / OOM | `esm` not installed or device out of memory | Install `esm`; switch `embedding_device` to `cpu`. |
| UniProt API timeout | network issue or rate limit | Sequences are cached locally; re-run hits the cache. |

---

## feat_list_features

### Task

Returns the full vocabulary of feature names this skill can compute, without
touching any data. Use it to build an `include_features` / `exclude_features`
allow-list before a generation run.

### Input

None.

### Output

A dict: `{ "protein_feature_names": [...], "molecule_2d_feature_names": [...], ... }`
(~47 protein scalars, ~45 RDKit 2D descriptors, plus any 3D / embedding names
when enabled).

### Examples

Normal:
```
feat_list_features()
```
Returns the available feature-name groups; feed the relevant names into
`include_features` / `exclude_features` on any of the three generation endpoints.

### Errors

None expected — this endpoint performs no I/O or computation beyond reading the
static name lists.

## feat_construct

### Task

Engineer new features from columns already present in the table, driven by a
JSON spec. Unlike the three generation endpoints (which derive descriptors from
external identifiers), construction works on columns already in the row. It is
**deterministic per row** (ratios, interactions, transforms, one-hot), so it is
safe to run after the train/test split — on `X_train` in feature-selection, and
inside every CV fold in training — without leaking test statistics. One-hot
levels are learned from the input table at call time; an unseen level in a later
partition maps to all-zero dummies when the spec sets `handle_unknown="zero"`.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `input_csv` | path | Yes | Table to construct from (typically already imputed) |
| `out_dir` | path | Yes | Directory to write the constructed table into |
| `spec_path` | path | Yes | Path to a JSON list of operation dicts (schema below) |
| `id_columns` | CSV str | No | Columns to pass through untouched and never used as construct inputs (identifiers) |
| `target_columns` | CSV str | No | Columns excluded from construct inputs (the prediction target must never feed construction); passed through |
| `drop_input_cols` | bool | No (default `false`) | Drop one-hot source columns after constructing |

**Spec schema** (`spec_path`): a JSON list; each entry one operation:

```json
[
  {"op": "one_hot", "columns": ["<cat_col>"], "drop_first": true, "handle_unknown": "zero"},
  {"op": "ratio", "numerator": "<num_col>", "denominator": "<den_col>", "name": "<num>_per_<den>"},
  {"op": "interaction", "a": "<col_a>", "b": "<col_b>", "name": "<a>_x_<b>"},
  {"op": "log1p", "columns": ["<col>"], "suffix": "_log"},
  {"op": "sqrt", "columns": ["<col>"], "suffix": "_sqrt"},
  {"op": "polynomial", "columns": ["<a>", "<b>"], "degree": 2, "interaction_only": false, "include_bias": false},
  {"op": "gaussian", "a": "<col_a>", "b": "<col_b>", "sigma": 1.0, "name": "gauss_<a>_<b>"}
]
```

**Construction methods (the three families used in the PC-Kb pipeline):**

1. **Second-order polynomial (`polynomial`)** — expands a numeric column set into
   originals + squares + pairwise interactions (`interaction_only=false`,
   `include_bias=false`). Use it to capture curvature and two-way nonlinearity.
   When `interaction_only=true`, only the pure-interaction terms are kept (the
   originals already exist in the table). Columns whose name collides with an
   existing column get a `_poly_` prefix so source columns are never overwritten.
2. **Pairwise ratio (`ratio`)** — for each pair, `numerator / denominator`
   (denominator zeros become NaN). Useful for relative-change patterns, e.g.
   `longitudinal LSPR(nm) / transverse LSPR(nm)` captures the LSPR spectral
   aspect ratio independent of absolute wavelength.
3. **Gaussian-kernel interaction (`gaussian`)** — `exp(-(a-b)^2 / (2σ²))` over a
   pair of numeric columns; a smooth, bounded [0,1] similarity feature. `sigma`
   defaults to the pooled std of `(a-b)` when omitted/zero, making it scale-free
   across different feature pairs. Captures non-linear proximity between two
   measurements (e.g. `zeta × pH`).

All construction is **deterministic per row**, so it is safe to run after the
split — on `X_train` in feature-selection and inside every CV fold in training —
without leaking test statistics. One-hot levels are learned from the input table
at call time; an unseen level maps to all-zero dummies when
`handle_unknown="zero"`. The target column(s) must be passed via
`target_columns` and is never used as a construct input.

### Output

Writes `<out_dir>/constructed.csv` (original columns + appended constructed
columns) and returns `{constructed_csv, n_samples, n_constructed,
constructed_columns, warnings}`.

### Examples

**One-hot a categorical + a ratio (written by the feature-engineering Step 4 spec):**
```
feat_construct(input_csv="<ws>/05_selected/_imputed/train.csv",
               out_dir="<ws>/05_selected/_constructed",
               spec_path="<ws>/02_screen/construct_spec.json",
               id_columns="uniprot_id",
               target_columns="logKb")
```

### Errors

| Condition | Error |
|-----------|-------|
| `spec_path` unreadable / not a JSON list | `ValueError: Cannot read construct spec ...` |
| `input_csv` empty | `ValueError: Input table is empty` |
| A spec op references a missing column | skipped + recorded in `warnings` (not fatal) |
