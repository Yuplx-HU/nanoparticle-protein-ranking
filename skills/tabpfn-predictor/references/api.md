# Trained-model inference — `tabpfn_predict`

Two endpoints: `tabpfn_predict` scores raw pairs with the trained PC-bond model;
`tabpfn_model_info` reports the frozen model's provenance.

## Signatures

```python
tabpfn_predict(
    input_csv: str,
    mirror_csv: str = "",
    truth_csv: str = "",
    out_csv: str = "",
    batch_cols: str = "paper_doi,sid",
    limit: int = 10,
) -> dict

tabpfn_model_info() -> dict
```

## Parameters

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `input_csv` | path | yes | — | Raw pair table in `00_raw/pairs.csv` schema |
| `mirror_csv` | path | no | auto | a/b-swapped raw table; derived from `input_csv` when absent |
| `truth_csv` | path | no | — | `paper_doi`, `unit_index`, `logKb`; enables ranking metrics |
| `out_csv` | path | no | — | Write the scored table here |
| `batch_cols` | str | no | `paper_doi,sid` | Columns identifying a batch |
| `limit` | int | no | 10 | Preview rows returned in the response |

## Input columns

13 columns are enough in `input_csv` (a full `00_raw/pairs.csv` also works):

| Column | Meaning |
|--------|---------|
| `paper_doi`, `sid` | batch keys |
| `unit_index_a`, `unit_index_b` | sample ids inside the batch |
| `first_chain_a`, `first_chain_b` | UniProt ids; sequence from cache or UniProt |
| `surface_smiles` | coating SMILES (RDKit-parsable) |
| `protein_conc_mol_l_a`, `protein_conc_mol_l_b` | per-side concentrations, > 0 |
| `size_dls_lat_nm` | hydrodynamic diameter (a model feature) |
| `zeta_np_mv` | zeta potential (interaction upstream) |
| `size_tem_lat_nm` | TEM diameter (interaction upstream) |

Optional: `y` (`1[logKb_A > logKb_B]`) enables accuracy/AUROC. The 13-column
input reproduces the full-table AUC exactly (0.611574074074074).

Descriptors are generated at call time by the training-time functions
(`protein_feature_generator.py` / `molecular_feature_generator.py`): 47 protein
descriptors from the sequence and 43 coating descriptors from the SMILES. The 16
training sequences ship cached; any other id is fetched from UniProt. Values match
the archived training descriptors bit-for-bit. `gor4` must be installed.

## Return value

```json
{
  "model": {"cond": "c16", "split": "pair_key_strict", "set": "set_3",
            "n_outer_train": 264, "n_features": 16,
            "source": "PC-bond 00_raw/pairs.csv + 00_raw/units.csv"},
  "n_rows": 66,
  "features": ["d_instability_index", "..."],
  "classification": {"n": 66, "acc": 0.652, "auc": 0.612},
  "ranking": {"n_batches": 36, "top1": 0.611, "down1": 0.528,
              "kendall_b": 0.139, "spearman_rho": 0.167},
  "preview": [{"paper_doi": "...", "p": 0.83, "p_mirror": 0.17, "s": 0.42, "rank": 1}],
  "pred_csv": "scored.csv"
}
```

`classification` appears only when `input_csv` has `y`; `ranking` requires batch
keys, `unit_index_a/b` and a `truth_csv` that covers every sample of the batch.

## Output columns (`out_csv`)

Input columns are preserved; these are appended:

| Column | When | Meaning |
|--------|------|---------|
| `p` | always | P(A stronger than B), from the fitted model |
| `p_mirror` | always | P(B stronger than A), from the swapped raw rows |
| `s` | batch keys | Net score of side A: `1/(n-1) * sum_j (p_ij - p_ji)` |
| `rank` | same | 1-based rank of side A in its batch, 1 = strongest |
| `top1`, `down1`, `kendall_b`, `spearman_rho` | + `truth_csv` | Batch-level metrics, broadcast to rows |

## Frozen pipeline

The server reproduces training exactly; none of these steps is configurable:

1. **Descriptor generation** — protein from sequence, coating from SMILES
2. **Pair features** — protein differences (A−B), concentration log10 difference,
   coating passthrough, shared condition columns
3. **Construction** — transformed by the `FoldTransform` fitted on the 264 training
   rows; `no_impute=True`, so NaN is preserved (the model was trained without imputation)
4. **Feature set** — the frozen 16 c16 columns
5. **CSV roundtrip** — the training matrix was written to CSV and read back;
   the server reproduces that so values are bit-identical
6. **Scoring** — `predict_proba` from `tabpfn.joblib`; no refit and no scaling

`tabpfn_model_info()` returns the source dataset md5s, training split, feature list,
imputation/standardization settings and artifact md5s.

## Errors

| Message | Cause |
|---------|-------|
| `raw pair table is missing columns` | required source column absent |
| `cannot fetch sequence for protein id` | UniProt id unresolved |
| `Invalid SMILES` | coating SMILES cannot be parsed by RDKit |
| `protein concentrations must be > 0` | log10 difference undefined |
| `truth_csv must contain ...` | wrong truth schema |

## Notes

- Deterministic: the model is loaded from disk; no sampling, no HPO, no fit.
- The checkpoint is TabPFN's pretrained `model_path="auto"` (CPU); the fitted
  artifact is the estimator conditioned on the 264 training rows.
- Ranking rules: scores within `1e-12` tie, n=2 batches are included, all-tied
  batches contribute 0 rather than being dropped.
