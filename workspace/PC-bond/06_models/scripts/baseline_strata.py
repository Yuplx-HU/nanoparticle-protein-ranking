"""Batch split: models vs the pair-memory baseline (B2), stratified by what training says about
each test protein pair; pooled over the 5 sets. Run: python 06_models/scripts/baseline_strata.py"""
import sys, os, glob, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as bl   # also changes the working directory to the repo root

COMBOS = sorted({os.path.basename(f)[:-4] for f in glob.glob("06_models/pred/c16/batch_cv/set_1/*.csv")})
rows, per_set = [], []
for task, s, tr, te in bl.sets():
    if task != "batch_cv":
        continue
    te = te.reset_index(drop=True).copy()
    te["B2"] = bl.predict(tr, te, "B2")
    wins = {}
    for r in tr.itertuples():
        wins.setdefault((r.protein_a, r.protein_b), []).append(r.y)
    def stratum(r):
        w = wins.get((r.protein_a, r.protein_b))
        if not w: return "unseen"
        return "unanimous" if (min(w) == max(w)) else "mixed"
    te["stratum"] = [stratum(r) for r in te.itertuples()]
    te["agrees"] = [ (lambda w: None if not w or min(w)!=max(w) else int(w[0]==r.y))(wins.get((r.protein_a, r.protein_b))) for r in te.itertuples()]
    key = ["paper_doi", "sid", "unit_index_a", "unit_index_b"]
    for c in COMBOS:
        P = pd.read_csv(f"06_models/pred/c16/batch_cv/set_{s}/{c}.csv", encoding="utf-8-sig")
        te = te.merge(P[key + ["p"]].rename(columns={"p": c}), on=key, how="left")
    te["set"] = s
    rows.append(te)
    for c in COMBOS + ["B2"]:
        per_set.append({"set": s, "combo": c, "auc": roc_auc_score(te.y, te[c])})
D = pd.concat(rows)
print("strata counts:", D.stratum.value_counts().to_dict())
print("unanimous pairs whose training outcome matches the test label:",
      f'{int(D.agrees.sum())}/{int(D.agrees.notna().sum())}')
out = {}
for st, g in D.groupby("stratum"):
    if g.y.nunique() < 2: continue
    out[st] = {c: roc_auc_score(g.y, g[c]) for c in COMBOS + ["B2"]}
T = pd.DataFrame(out)
T["mean16"] = np.nan
print(T.round(3).to_string())
print("mean over 16 combos (tabpfn counted once):", T.drop(index="B2").mean().round(3).to_dict())
S = pd.DataFrame(per_set).pivot(index="combo", columns="set", values="auc")
beat = (S.drop(index="B2") > S.loc["B2"]).sum(axis=1)
print("sets (of 5) where combo AUROC > B2:\n", beat.to_string())
print("B2 per-set AUROC:", S.loc["B2"].round(3).to_dict())
