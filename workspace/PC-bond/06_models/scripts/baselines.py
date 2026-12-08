"""Protein-identity baselines for the within-batch ranking paper.
Run from anywhere:  python 06_models/scripts/baselines.py
B1 'protein strength': Bradley-Terry on protein identity fitted on outer-train pairs (L2, lambda=1);
   unseen proteins get beta=0.  p_ab = sigmoid(beta_a - beta_b).
B2 'pair memory': if the ordered protein pair was seen in training, p = smoothed win rate of a over b;
   otherwise fall back to B1.
Both are antisymmetric (p_ba = 1 - p_ab), so the net score reduces to the mean of (2p-1)."""
import sys, os, json
from pathlib import Path
WS = Path(__file__).resolve().parents[2]
os.chdir(WS)                                   # data paths below are relative to the repo root
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(WS / "lib"))
from rank_metrics_local import unit_truth, batch_metrics

units = pd.read_csv("00_raw/units.csv", encoding="utf-8-sig")
truth = unit_truth(units)

def sets():
    for task in ("batch_cv", "source_cv"):
        for s in range(1, 6):
            d = f"04_split/{task}/set_{s}/fold_1"
            tr = pd.concat([pd.read_csv(f"{d}/train.csv", encoding="utf-8-sig"),
                            pd.read_csv(f"{d}/val.csv", encoding="utf-8-sig")])
            yield task, s, tr, pd.read_csv(f"{d}/test.csv", encoding="utf-8-sig")
    d = "04_split/pair_key_strict/set_3"
    yield "pair_key_strict", 3, pd.read_csv(f"{d}/train.csv", encoding="utf-8-sig"), \
        pd.read_csv(f"{d}/test.csv", encoding="utf-8-sig")

def fit_bt(tr, lam=1.0):
    prots = sorted(set(tr.protein_a) | set(tr.protein_b)); ix = {p: i for i, p in enumerate(prots)}
    a = tr.protein_a.map(ix).to_numpy(); b = tr.protein_b.map(ix).to_numpy(); y = tr.y.to_numpy(float)
    def f(beta):
        z = beta[a] - beta[b]; p = 1 / (1 + np.exp(-z))
        loss = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).sum() + lam * (beta ** 2).sum()
        g = np.zeros_like(beta); r = p - y
        np.add.at(g, a, r); np.add.at(g, b, -r)
        return loss, g + 2 * lam * beta
    beta = minimize(f, np.zeros(len(prots)), jac=True, method="L-BFGS-B").x
    return {p: beta[i] for p, i in ix.items()}

def predict(tr, te, mode):
    beta = fit_bt(tr)
    bt = lambda a, b: 1 / (1 + np.exp(-(beta.get(a, 0.0) - beta.get(b, 0.0))))
    wins = {}
    for r in tr.itertuples():
        for (u, v, w) in ((r.protein_a, r.protein_b, r.y), (r.protein_b, r.protein_a, 1 - r.y)):
            wins.setdefault((u, v), []).append(w)
    out = []
    for r in te.itertuples():
        if mode == "B2" and (r.protein_a, r.protein_b) in wins:
            w = wins[(r.protein_a, r.protein_b)]
            out.append((sum(w) + 0.5) / (len(w) + 1))      # smoothed win rate
        else:
            out.append(bt(r.protein_a, r.protein_b))
    return np.array(out)

def rank_rows(te, p):
    te = te.copy(); te["p"] = p; rows = []
    for (doi, sid), g in te.groupby(["paper_doi", "sid"], sort=False):
        ids = sorted(set(g.unit_index_a) | set(g.unit_index_b))
        tot = {i: 0.0 for i in ids}
        for r in g.itertuples():
            d = r.p - (1 - r.p); tot[r.unit_index_a] += d; tot[r.unit_index_b] -= d
        s = {i: tot[i] / (len(ids) - 1) for i in ids}
        m = batch_metrics(s, {i: truth[(doi, i)] for i in ids}); rows.append(m)
    return pd.DataFrame(rows)

def main():
  res = {}
  for mode in ("B1", "B2"):
      agg = {}
      for task, s, tr, te in sets():
          p = predict(tr, te, mode)
          auc = roc_auc_score(te.y, p) if te.y.nunique() > 1 else np.nan
          pred = (p > 0.5).astype(int); tp = ((pred == 1) & (te.y == 1)).sum(); tn = ((pred == 0) & (te.y == 0)).sum()
          fp = ((pred == 1) & (te.y == 0)).sum(); fn = ((pred == 0) & (te.y == 1)).sum()
          den = np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
          mcc = (tp*tn - fp*fn) / den if den > 0 else 0.0
          a = agg.setdefault(task, {"auc": [], "mcc": [], "ties": 0, "n": 0, "rank": []})
          a["auc"].append(auc); a["mcc"].append(mcc); a["ties"] += int((p == 0.5).sum()); a["n"] += len(p)
          a["rank"].append(rank_rows(te, p))
      for task, a in agg.items():
          R = pd.concat(a["rank"]); r2 = R[R.n == 2]; r3 = R[R.n >= 3]
          res[(mode, task)] = dict(AUROC=np.mean(a["auc"]), MCC=np.mean(a["mcc"]),
              top1_n2=r2.top1.mean(), n_b2=len(r2),
              tau_n3=r3.kendall_b.fillna(0).mean(), n_b3=len(r3), top1_n3=r3.top1.mean(),
              tied_pairs=f'{a["ties"]}/{a["n"]}')
  print(pd.DataFrame(res).T.round(3).to_string())


if __name__ == "__main__":
    main()
