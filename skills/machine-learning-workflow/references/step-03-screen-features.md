---
required_skills: [bioai-skill-runtime, feature-generation]
---

# Step 4 — Coarse feature screening & sign-off [HUMAN]

The leakage gate. The agent classifies every column into **drop / keep /
expand / construct-source** and records the decision as two intermediate files,
then the human inspects and approves (or edits) before any feature is computed or
selected. Construction is *planned* here (as a spec) but *executed* later, after
the split (Step 7 on train, Step 9 per fold).

- **Task:** Classify every feature column and record the plan + the construction
  spec as intermediate files; get human approval.
- **Input:** `columns` from Step 1; confirmed `target_column` + `task_type` from
  Step 2; the discovery reports from Step 1.
- **Output directory:** `<ws>/02_screen/` — the screening artifacts, kept for audit.

  | Path | Contents |
  |---|---|
  | `<ws>/02_screen/feature_plan.csv` | one row per source column: `column, decision, method, reason` (`decision` ∈ keep/drop/expand/construct) |
  | `<ws>/02_screen/construct_spec.json` | the list of construction operations to apply later (see below) |

- **Procedure (agent screens first, then asks):**
  1. For each column decide:
     - **drop** — non-computable text/metadata (paper title, row id, `doi`, URL,
       free text) and any column that algebraically derives from the target
       (the thermodynamic twin, the log of the target, an index). Flag leaks for
       the human.
     - **keep** — computable numeric or categorical feature columns to pass through.
     - **expand** — identifier columns that expand into computed descriptors:
       `uniprot_id`/`uniprot` → `feat_generate_protein` (+ optionally
       `feat_generate_embeddings`); `SMILES`/`smiles` → `feat_generate_molecule`.
     - **construct** — an existing column that feeds a *constructed* feature
       (e.g. a categorical used for one-hot, or two numerics whose ratio is
       informative). The actual transform is recorded in `construct_spec.json`,
       not applied here.
  2. Write `feature_plan.csv` with the decision + one-line reason per column.
  3. Write `construct_spec.json` — a JSON list of operations (see the spec schema
     below). Only include constructs the agent judges informative; prefer a small,
     interpretable set. Surface-modification / buffer one-hot encoding is the
     typical open-set categorical that benefits from construction.
  4. **Present the plan to the human** (the mandatory AGENT recommendation that
     precedes the HUMAN gate) and ask the questions below.
- **Construction spec schema** (`construct_spec.json`): a JSON list, each entry
  one op. `feat_construct` (Step 7 / 9) consumes it verbatim.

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

  **Construction families (documented in `feature-generation` → `references/generation.md`):**
  - **Second-order polynomial** (`polynomial`, `interaction_only=false`): originals + squares + pairwise interactions; captures curvature / two-way nonlinearity. Colliding column names get a `_poly_` prefix so source columns are never overwritten.
  - **Pairwise ratio** (`ratio`): `num/den` for relative-change patterns (e.g. LSPR longitudinal/transverse spectral aspect ratio).
  - **Gaussian-kernel interaction** (`gaussian`): `exp(-(a-b)^2/(2σ²))`, a bounded [0,1] similarity feature; `sigma` defaults to the pooled std of `(a-b)` when omitted/zero, making it scale-free across feature pairs.
  - One-hot is the typical open-set categorical treatment (`handle_unknown="zero"` so unseen levels map to all-zero).

  **PC-Kb convention:** `flow speed(rpm)` and `binding sites(1)` are self-imputed and
  unreliable (most papers never report them) — they are marked **drop** in
  `feature_plan.csv` and MUST NOT feed any construct. Construction operates only on
  the **kept numeric columns** (the physical descriptors) and the one-hot targets.

- **Questions the agent MUST ask:**
  1. "I plan to DROP: `<to_drop>`. KEEP: `<to_keep>`. EXPAND: `<to_extend>`.
     CONSTRUCT: `<construct_spec summary>`. Approve, or tell me what to change?"
  2. "Any column I marked keep should instead be dropped or expanded, or vice
     versa? In particular, confirm no column algebraically derives from the target
     `<target_column>` — those must be dropped as leaks."
- **Pass down:** `feature_plan.csv` + `construct_spec.json` → Step 4 (expand) and
  → Step 7 / Step 9 (construct).
