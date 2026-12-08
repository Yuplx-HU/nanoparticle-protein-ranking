"""Regression check: do the shipped summary tables reproduce from the stored hyperparameters?

For every RF / SVM / XGBoost run of one feature set, refit the model with the hyperparameters
stored in its `final_<model>.json`, predict the test matrix in both orientations, compute the
ranking metrics with `scripts/lib/rank_metrics_local.py` and compare with the row of
`summary.csv`. TabPFN is skipped (it needs the checkpoint and is not searched).

    python 08_audit/scripts/refit_check.py [--cond c16] [--tol 1e-6]

A run counts as *reproduced* when the refit AUROC equals the stored one. Differences in AUROC
come from library versions (XGBoost, scikit-learn) and are listed separately: for those runs
the ranking metrics cannot be compared. For reproduced runs, every ranking metric must match;
any mismatch there is a bug.

Output: `08_audit/refit_check_<cond>.csv` (one row per run) and a summary on stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))
sys.path.insert(0, str(WS.parents[1] / "servers" / "traditional-ml-trainer"))
import model_parameters as mp  # noqa: E402
import rank_metrics_local as R  # noqa: E402

SPLITS = {"batch_cv": [f"set_{i}" for i in range(1, 6)],
          "source_cv": [f"set_{i}" for i in range(1, 6)],
          "pair_key_strict": ["set_3"]}
MODELS = ["rf", "svm", "xgb_noimp"]
SEARCHES = ["nosearch", "random", "grid", "bayes", "optuna"]
IDENT = ["paper_doi", "sid", "unit_index_a", "unit_index_b"]
METRICS = ["top1_n2", "kendall_b_n3", "spearman_rho_n3", "down1_n3"]

UNITS = pd.read_csv(WS / "00_raw" / "units.csv", encoding="utf-8-sig")
TRUTH = R.unit_truth(UNITS)


def matrix(d: Path, part: str, noimp: bool, mirror: bool = False):
    suf = "_noimp" if noimp else ""
    fn = f"X_test_mirror_selected{suf}.csv" if mirror else f"X_{part}_selected{suf}.csv"
    df = pd.read_csv(d / fn, encoding="utf-8-sig", low_memory=False)
    return df.drop(columns="y").to_numpy(float), df["y"].to_numpy(int)


def final_json(cond: str, split: str, s: str, model: str, search: str) -> Path:
    if search == "bayes":                       # the main grid is mirrored next to the features
        return WS / "05_selected" / cond / split / s / f"final_{model}.json"
    return WS / "06_models/hpo" / search / cond / split / s / f"final_{model}.json"


def build(model: str, best: dict):
    base = model[:-6] if model.endswith("_noimp") else model
    fixed = getattr(mp, f"{base}_parameters")("classification", "bayes", 1412)[0]
    est = mp.create_estimator("classification", base, **fixed)
    if "n_jobs" in est.get_params():
        est.set_params(n_jobs=1)
    return est.set_params(**best) if best else est


def predict_pair(est, X, Xm):
    """Original and mirrored orientation, scaled with one shared factor (see 03_train_grid)."""
    if hasattr(est, "decision_function"):
        z1, z2 = est.decision_function(X), est.decision_function(Xm)
        sd = float(np.std(np.r_[z1, z2])) or 1.0
        return 1 / (1 + np.exp(-z1 / sd)), 1 / (1 + np.exp(-z2 / sd))
    return est.predict_proba(X)[:, 1], est.predict_proba(Xm)[:, 1]


def rank_scope(ident: pd.DataFrame, p, pm) -> dict:
    rows = []
    for (doi, sid), g in ident.assign(p=p, p_mirror=pm).groupby(["paper_doi", "sid"], sort=False):
        ids = sorted(set(g.unit_index_a) | set(g.unit_index_b))
        m = R.batch_metrics(R.net_scores(g, "p", "p_mirror").to_dict(), {i: TRUTH[(doi, i)] for i in ids})
        rows.append({**m, "n": len(ids)})
    b = pd.DataFrame(rows)
    return {"top1_n2": b[b.n == 2].top1.mean(), "kendall_b_n3": b[b.n >= 3].kendall_b.mean(),
            "spearman_rho_n3": b[b.n >= 3].spearman_rho.mean(), "down1_n3": b[b.n >= 3].down1.mean()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="c16", choices=["c08", "c12", "c16", "c20"])
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()

    stored = pd.concat(
        [pd.read_csv(WS / "06_models" / "summary.csv", encoding="utf-8-sig").assign(search="bayes")] +
        [pd.read_csv(WS / "06_models/hpo" / s / "summary.csv", encoding="utf-8-sig").assign(search=s)
         for s in SEARCHES if s != "bayes"])
    stored = stored[stored.cond == a.cond].set_index(["split", "set", "model", "search"])

    out = []
    for split, sets in SPLITS.items():
        for s in sets:
            d = WS / "05_selected" / a.cond / split / s
            tf = WS / "04_split" / split / s / "fold_1" / "test.csv"
            if not tf.is_file():
                tf = WS / "04_split" / split / s / "test.csv"
            ident = pd.read_csv(tf, encoding="utf-8-sig")[IDENT]
            for model in MODELS:
                noimp = model.endswith("_noimp")
                X1, y1 = matrix(d / "fold_1", "train", noimp)
                X2, y2 = matrix(d / "fold_1", "val", noimp)
                Xo, yo = np.vstack([X1, X2]), np.r_[y1, y2]
                Xt, yt = matrix(d / "fold_1", "test", noimp)
                Xm, _ = matrix(d / "fold_1", "test", noimp, mirror=True)
                if not noimp:
                    sc = StandardScaler().fit(Xo)
                    Xo, Xt, Xm = sc.transform(Xo), sc.transform(Xt), sc.transform(Xm)
                for search in SEARCHES:
                    best = json.loads(final_json(a.cond, split, s, model, search)
                                      .read_text(encoding="utf-8"))["best_params"]
                    p, pm = predict_pair(build(model, best).fit(Xo, yo), Xt, Xm)
                    ref = stored.loc[(split, s, model, search)]
                    row = {"split": split, "set": s, "model": model, "search": search,
                           "auc_refit": roc_auc_score(yt, p), "auc_stored": float(ref["auc"]),
                           **{f"{k}_refit": v for k, v in rank_scope(ident, p, pm).items()},
                           **{f"{k}_stored": float(ref[k]) for k in METRICS}}
                    out.append(row)
            print(f"{split}/{s} done", flush=True)

    df = pd.DataFrame(out)
    df["reproduced"] = (df.auc_refit - df.auc_stored).abs() < a.tol
    for k in METRICS:
        df[f"{k}_ok"] = ((df[f"{k}_refit"].fillna(0) - df[f"{k}_stored"].fillna(0)).abs() < a.tol)
    df.to_csv(WS / "08_audit" / f"refit_check_{a.cond}.csv", index=False)

    rep = df[df.reproduced]
    print(f"\n{a.cond}: {len(df)} runs, {len(rep)} reproduced exactly (AUROC), "
          f"{len(df) - len(rep)} differ by library version")
    for k in METRICS:
        bad = rep[~rep[f"{k}_ok"]]
        print(f"  {k:16s} mismatches among reproduced runs: {len(bad)}")
        if len(bad):
            print(bad[["split", "set", "model", "search", f"{k}_refit", f"{k}_stored"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
