---
name: feature-generation
description: Compute numeric features from biological identifiers and write an ml_features feature matrix (features.csv only — the CSV is self-describing via its header and column dtypes) for downstream modelling. Three independent endpoints each run one method — protein physicochemical scalars from UniProt IDs (feat_generate_protein), RDKit molecular descriptors from SMILES (feat_generate_molecule), ESM sequence embeddings from UniProt IDs (feat_generate_embeddings) — so new extraction methods are added as new endpoints, not by bloating one interface.
version: 0.1.0
kind: tool
---

# Feature Generation

## Overview
Turns a raw table of biological identifiers into a modelling-ready feature matrix. Each extraction method is exposed as its own single-point endpoint; combine methods by running the relevant endpoints into separate `out_dir`s and merging the resulting `features.csv` files (a workflow skill orchestrates this):

- **Protein features** (`feat_generate_protein`) — resolves a UniProt ID into ~47 physicochemical scalars (via the UniProt REST API, cached locally).
- **Molecule features** (`feat_generate_molecule`) — derives ~45 RDKit 2D descriptors (optionally 3D) from a SMILES string.
- **Sequence embeddings** (`feat_generate_embeddings`) — appends high-dimensional ESM sequence embeddings from a UniProt ID.

Each endpoint writes a single self-describing `features.csv`. Target and identifier columns are preserved; leakage-prone columns can be excluded via `exclude_features`. Adding a new extraction method means adding a new endpoint, not extending one signature.

## Modules
| Module | Purpose | Reference |
|--------|---------|-----------|
| Protein features | Compute ~47 protein physicochemical scalars from UniProt IDs | `references/generation.md` |
| Molecule features | Compute ~45 RDKit 2D descriptors (optionally 3D) from SMILES | `references/generation.md` |
| Sequence embeddings | Compute ESM sequence embeddings from UniProt IDs | `references/generation.md` |
| Construct features | Engineer new features from in-table columns per a JSON spec (one-hot / ratio / interaction / log1p / sqrt / polynomial / gaussian) | `references/generation.md` |
| List features | Return available feature names without computing anything | `references/generation.md` |

## Custom folders
| Folder | Contents |
|--------|----------|
| `requirements.txt` | Optional heavy deps (`rdkit`, `biopython`, `gor4`, `esm`); lazy-loaded inside the functions that need them. |
