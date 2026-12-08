---
name: tabpfn-predictor
description: >
  End-to-end binding-preference prediction with the trained PC-bond TabPFN model.
  Takes raw pair rows in the PC-bond 00_raw/pairs.csv schema and runs the frozen
  feature pipeline (descriptor generation, pair differencing, construction, frozen
  feature set) before scoring with the model fitted on the 264-row training set.
  No feature preparation or reference set is supplied by the caller, and nothing
  is retrained. Optional ground truth adds top1 / down1 / Kendall tau-b /
  Spearman; mirrored pairs add net scores and within-batch ranks.
version: 2.0.0
kind: tool
---

# tabpfn-predictor

## Overview

The served artifact is **the model trained on PC-bond's own training split** —
not a reference set and not a fresh fit. It is c16 / `pair_key_strict` / `set_3`,
fitted on the 264-row outer_train (fold_1 train + val). Everything needed to go
from a raw pair row to a prediction lives in the skill:

```
servers/tabpfn-predictor/
  core.py                  end-to-end inference pipeline
  fold_transform.py        the frozen construction transform
  server.py                MCP tool + HTTP route
  model/
    tabpfn.joblib           fitted TabPFN (264-row training set)
    fold_transform.joblib   fitted on the same 264 rows (no imputation)
    protein_feature_generator.py   protein descriptors (training-time function)
    molecular_feature_generator.py coating descriptors (training-time function)
    protein_sequences.csv          cached sequences for the 16 training proteins
    construct_spec.json     frozen construction rules
    model.json              provenance, features, md5s
```

No workspace, gateway, retraining or reference set is required. `gor4` must be installed for the protein secondary-structure features.

## When to use

- You have raw nanoparticle–protein pairs and want binding-preference probabilities.
- You want to rank candidate proteins for one nanoparticle formulation.
- You want the exact PC-bond model output, not a recalibration on new data.

Not for: training, regression on logKb, or pairs outside the feature schema the
model was trained with (unknown `first_chain` / `surface_smiles` will be rejected).

## Input contract

A CSV in the `00_raw/pairs.csv` schema. **Only 13 columns are needed** (passing
the full table is fine — extra columns are ignored unless the frozen transform uses them):

| Column | Meaning |
|--------|---------|
| `paper_doi`, `sid` | batch keys |
| `unit_index_a`, `unit_index_b` | sample ids inside the batch |
| `first_chain_a`, `first_chain_b` | protein keys, e.g. `P02769` |
| `surface_smiles` | coating SMILES |
| `protein_conc_mol_l_a`, `protein_conc_mol_l_b` | per-side concentrations (> 0) |
| `size_dls_lat_nm` | hydrodynamic diameter |
| `zeta_np_mv` | zeta potential (feeds an interaction feature) |
| `size_tem_lat_nm` | TEM diameter (feeds an interaction feature) |
| `y` | `1[logKb_A > logKb_B]`; optional, enables accuracy / AUROC |

Why so few: of the model's 16 features, 11 are protein descriptors, 2 are
coating descriptors, 1 is the concentration ratio, and 2 are engineered from the
three size/zeta columns above. The server derives all of them using the training-time feature
generators — see "Feature generation" below. One row = one ordered pair (A, B) from the same batch.

Optional arguments:
- `mirror_csv`: a/b-swapped raw table; derived automatically when absent.
- `truth_csv`: `paper_doi`, `unit_index`, `logKb`; enables ranking metrics.

## Feature generation (no lookup tables)

The server calls the **same functions used in training** — `protein_feature_generator.py`
and `molecular_feature_generator.py` — on the IDs/SMILES you supply. Given a
`first_chain` id it resolves the amino-acid sequence (from the bundled cache, or
UniProt) and computes 47 protein descriptors; given a `surface_smiles` it computes
43 coating descriptors with RDKit/Mordred. Both are the exact training-time
implementations, so no precomputed descriptor table is needed and new proteins /
coatings are supported as long as their sequence and SMILES resolve.

Verified: for the training proteins/coatings the dynamically generated descriptors
match the archived training values bit-for-bit (0 mismatches across 47+43 columns).

## Pipeline (frozen, in order)

1. Feature generation — protein descriptors from sequence, coating descriptors from SMILES
2. Pair features — protein descriptors as A−B differences; concentration as log10(A/B);
   coating descriptors passthrough; shared condition columns
3. Construction — `FoldTransform` fitted on the 264 training rows, `no_impute=True`
   (missing values stay NaN, matching how the model was trained)
4. Frozen 16 columns, written/read through CSV exactly as in training
5. Scoring — `predict_proba` from the fitted model (no refit, no scaling)
6. Optional mirror direction -> net score `s`, rank, and batch metrics

`tabpfn_model_info` returns the training split, feature list, settings and md5s.

## Conventions

- `p` is P(A stronger than B); decision threshold 0.5 for accuracy.
- Net score: `s_i = 1/(n-1) * sum_j (p_ij - p_ji)`, using the mirror prediction.
- Ranking metrics: scores within `1e-12` tie, n=2 batches are included, all-tied
  batches contribute 0.
- Ranks are 1-based, 1 = strongest.

## Quick start

```bash
python servers/tabpfn-predictor/server.py --http --port=8762
curl -X POST http://127.0.0.1:8762/tabpfn_predict \
  -H "Content-Type: application/json" \
  -d '{"input_csv": "pairs.csv", "truth_csv": "units_truth.csv", "out_csv": "scored.csv"}'
```

```python
import sys; sys.path.insert(0, "servers/tabpfn-predictor")
import core
core.predict_pairs("pairs.csv", truth_csv="units_truth.csv", out_csv="scored.csv")
print(core.model_info()["n_outer_train"])
```

## Requirements

`tabpfn>=2.1,<3`, `scikit-learn>=1.4`, `numpy>=1.24`, `pandas>=2.0`,
`torch>=2.0`, `joblib`. The checkpoint resolves through `model_path="auto"`
(cache under `%APPDATA%/tabpfn` on Windows, `~/.cache/tabpfn` elsewhere); the
first run on a new machine needs network access to fetch it.
