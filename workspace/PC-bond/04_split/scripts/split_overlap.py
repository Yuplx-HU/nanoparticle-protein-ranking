"""Table 1: size of the splits and overlap between test and training sets.

For every set of the three splits:
    protein-pair overlap      share of test pairs whose two proteins also formed a pair in training
                              (in either orientation)
    particle-attribute overlap  share of test pairs that match some training sample in core material,
                              morphology, short TEM axis and class of surface modification.
                              A missing value never matches, so samples without a recorded TEM size
                              do not count as overlapping (counting missing as equal raises the
                              batch-split range from 56.3-77.9% to 77.9-98.6%)

Training pairs combine the inner training and validation folds (fold_1 train + val).
Ranges over the sets of one split are printed as in Table 1; per-set values go to
`04_split/split_overlap.csv`.

    python 04_split/scripts/split_overlap.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[2]
SPLITS = {"batch_cv": "Batch", "source_cv": "Source", "pair_key_strict": "Protein"}
ATTR = ["np_core", "np_shape", "size_tem_lat_nm", "surface_smiles_type"]


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def attr_keys(df: pd.DataFrame) -> pd.Series:
    """One key per row; None where any attribute is missing."""
    keys = ["|".join(str(v) for v in r) for r in df[ATTR].itertuples(index=False)]
    return pd.Series([k if ok else None for k, ok in zip(keys, df[ATTR].notna().all(axis=1))], index=df.index)


def one_set(d: Path) -> dict:
    fd = d / "fold_1" if (d / "fold_1" / "test.csv").is_file() else d
    tr = pd.concat([read(fd / "train.csv"), read(fd / "val.csv")], ignore_index=True)
    te = read(fd / "test.csv")
    pairs = set(zip(tr.protein_a, tr.protein_b)) | set(zip(tr.protein_b, tr.protein_a))
    pp = [(a, b) in pairs for a, b in zip(te.protein_a, te.protein_b)]
    # a training sample is described by the shared particle attributes of the pairs it appears in
    seen = set(attr_keys(tr).dropna())
    pa = [k is not None and k in seen for k in attr_keys(te)]
    return {"train_pairs": len(tr), "test_pairs": len(te),
            "test_batches": te.sid.nunique(),
            "test_proteins": len(set(te.protein_a) | set(te.protein_b)),
            "test_publications": te.paper_doi.nunique(),
            "protein_pair_overlap": sum(pp) / len(te),
            "particle_attribute_overlap": sum(pa) / len(te)}


def main() -> int:
    rows = []
    for split, name in SPLITS.items():
        for d in sorted((WS / "04_split" / split).glob("set_*")):
            rows.append({"split": name, "set": d.name, **one_set(d)})
    df = pd.DataFrame(rows)
    df.to_csv(WS / "04_split" / "split_overlap.csv", index=False)
    for name, g in df.groupby("split", sort=False):
        rng = lambda c, f=lambda v: f"{v:.0f}": (f(g[c].min()) if g[c].min() == g[c].max()
                                                   else f"{f(g[c].min())}–{f(g[c].max())}")
        pct = lambda v: f"{100 * v:.1f}%"
        print(f"{name:8s} sets {len(g)}  train {rng('train_pairs')}  test {rng('test_pairs')}  "
              f"batches {rng('test_batches')}  proteins {rng('test_proteins')}  "
              f"publications {rng('test_publications')}  "
              f"pair overlap {rng('protein_pair_overlap', pct)}  "
              f"attribute overlap {rng('particle_attribute_overlap', pct)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
