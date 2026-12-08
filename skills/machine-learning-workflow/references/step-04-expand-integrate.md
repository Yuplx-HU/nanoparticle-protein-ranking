---
required_skills: [bioai-skill-runtime, feature-generation]
---

# Step 5 — Expand & integrate features [CODE]

Run each `expand` entry from Step 4 through the matching `feature-generation`
endpoint into its own `out_dir`, then merge every extended table (plus the kept
raw columns) into one integrated table. Expansion is deterministic per row, so
it is safe to run before the split.

- **Task:** For each `expand` entry, compute descriptors via `feature-generation`,
  then integrate the original kept columns + all computed descriptors into a
  single wide table.
- **Input:** `<ws>/00_raw/raw.csv`; `feature_plan.csv` (`expand` rows) +
  `construct_spec.json` from Step 4.
- **Output directory:** `<ws>/03_expanded/` — one directory per extension method,
  plus the merged table.

  | Path | Written when | Contents |
  |---|---|---|
  | `<ws>/03_expanded/protein/features.csv` | a `uniprot` column is expanded | original columns + protein physicochemical descriptors |
  | `<ws>/03_expanded/embeddings/features.csv` | ESM embeddings requested in Step 4 | original columns + ESM embedding dims |
  | `<ws>/03_expanded/molecule/features.csv` | a `SMILES` column is expanded | original columns + RDKit molecular descriptors |
  | `<ws>/03_expanded/integrated.csv` | always | the merged table: kept raw columns + all computed descriptors (the dataset-agnostic modelling table) |

- **Procedure:** For each `expand` method in Step 4, call the matching endpoint
  with `input_csv=<ws>/00_raw/raw.csv`, `out_dir=<ws>/03_expanded/<method>`:
  - `uniprot_id`/`uniprot` → `feat_generate_protein`
    (`uniprot_col=<col>`). Add `feat_generate_embeddings`
    (`uniprot_col=<col>`, `embedding_level=sequence`) only if the human requested
    ESM embeddings in Step 4.
  - `SMILES`/`smiles` → `feat_generate_molecule` (`smiles_col=<col>`; add
    `use_3d=true` only if requested).
  Then merge the `features.csv` outputs (they share the original identifier
  columns) and append the Step-4 `keep` columns that were not already present,
  dropping the Step-4 `drop` columns and the `target`-deriving leaks. Write
  `<ws>/03_expanded/integrated.csv`.
- **Report:** which extensions ran, how many descriptors each produced, any
  dropped IDs/SMILES, and the final integrated column count.
- **Pass down:** `<ws>/03_expanded/integrated.csv` → Step 5.
