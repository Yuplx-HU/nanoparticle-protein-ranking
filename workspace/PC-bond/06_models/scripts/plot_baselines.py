"""Fig. 2: what protein identity alone achieves, and where the models add information.

(a) AUROC under the three splits for the protein-strength baseline, the pair-memory baseline, TabPFN and
    the 16 model-strategy combinations (range of the combination means, tick at their mean).
    Small dots are the single test sets; the dashed line is chance.
(b) Batch split, test pairs grouped by what the training set says about their protein pair
    (`unanimous`: every training pair of the same two proteins resolved the same way; `mixed`: outcomes
    differed between training batches). AUROC pooled over the five test sets, as in Table 3.

All numbers come from the stored test predictions (`06_models/pred/c16/`) and from the baselines of
`06_models/scripts/baselines.py`; nothing is refitted. The plotted values are written to
`06_models/figures/fig_baselines_data.csv`.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WS / "06_models" / "scripts"))
sys.path.insert(0, str(WS / "lib"))
import baselines as bl                                   # noqa: E402  (changes cwd to WS)
from fig_common import plt, COND_STYLE                 # noqa: E402

OUT = WS / "06_models" / "figures"
KEY = ["paper_doi", "sid", "unit_index_a", "unit_index_b"]
TASKS = [("batch_cv", "Batch split"), ("source_cv", "Source split"), ("pair_key_strict", "Protein split")]
GREY1, GREY2 = "#B5B5B5", "#6B6B6B"           # protein strength, pair memory
BLUE_DOT, BLUE_BAND = COND_STYLE[2][1], COND_STYLE[0][0]


def combo_files(task: str, s: int) -> dict[str, Path]:
    d = WS / "06_models" / "pred" / "c16" / task / f"set_{s}"
    return {f.stem: f for f in sorted(d.glob("*.csv"))}


def collect():
    """Per-set AUROC of every method, plus pooled strata for the batch split."""
    rows, strata = [], []
    for task, s, tr, te in bl.sets():
        te = te.reset_index(drop=True).copy()
        te["B1"] = bl.predict(tr, te, "B1")
        te["B2"] = bl.predict(tr, te, "B2")
        files = combo_files(task, s)
        for name, f in files.items():
            P = pd.read_csv(f, encoding="utf-8-sig")[KEY + ["p"]].rename(columns={"p": name})
            te = te.merge(P, on=KEY, how="left")
        assert te[list(files)].notna().all().all(), (task, s)
        if task == "batch_cv":
            wins = {}
            for r in tr.itertuples():
                wins.setdefault((r.protein_a, r.protein_b), []).append(r.y)

            def stratum(r):
                w = wins.get((r.protein_a, r.protein_b))
                return "unseen" if not w else ("unanimous" if min(w) == max(w) else "mixed")
            te["stratum"] = [stratum(r) for r in te.itertuples()]
            strata.append(te.assign(set=s))
        for m in ["B1", "B2"] + list(files):
            rows.append({"task": task, "set": s, "method": m,
                         "auc": roc_auc_score(te.y, te[m]) if te.y.nunique() > 1 else np.nan})
    return pd.DataFrame(rows), pd.concat(strata)


def main() -> int:
    per_set, D = collect()
    combos = sorted(set(per_set.method) - {"B1", "B2"})
    assert len(combos) == 16, combos
    tab = "bayes__tabpfn_noimp"
    assert tab in combos
    # Panel (a) uses the AUROC of `summary.csv` (SVM: decision function), i.e. Tables 2 and S1; the stored
    # probabilities of saturated SVM models tie slightly, so recomputing from them differs in the third decimal.
    S = pd.concat([pd.read_csv(WS / "06_models" / "summary.csv", encoding="utf-8-sig").assign(search="bayes")] +
                  [pd.read_csv(WS / "06_models/hpo" / s / "summary.csv", encoding="utf-8-sig").assign(search=s)
                   for s in ["grid", "nosearch", "optuna", "random"]])
    S = S[S.cond == "c16"].set_index(["split", "set", "search", "model"]).auc
    per_set["auc"] = [S[(r.task, f"set_{r.set}", *r.method.split("__"))] if "__" in r.method else r.auc
                      for r in per_set.itertuples()]

    # ---- (a) split-level values
    a_rows = []
    for task, _ in TASKS:
        g = per_set[per_set.task == task]
        mean = g.groupby("method").auc.mean()
        a_rows.append({"panel": "a", "group": task, "method": "protein strength", "mean": mean["B1"],
                       "lo": np.nan, "hi": np.nan, "sets": g[g.method == "B1"].auc.tolist()})
        a_rows.append({"panel": "a", "group": task, "method": "pair memory", "mean": mean["B2"],
                       "lo": np.nan, "hi": np.nan, "sets": g[g.method == "B2"].auc.tolist()})
        a_rows.append({"panel": "a", "group": task, "method": "TabPFN", "mean": mean[tab],
                       "lo": np.nan, "hi": np.nan, "sets": g[g.method == tab].auc.tolist()})
        cm = mean[combos]
        a_rows.append({"panel": "a", "group": task, "method": "16 combinations", "mean": cm.mean(),
                       "lo": cm.min(), "hi": cm.max(), "sets": []})

    # ---- (b) strata of the batch split, pooled over the five sets
    b_rows = []
    for st in ["unanimous", "mixed"]:
        g = D[D.stratum == st]
        n = len(g)
        auc = {m: roc_auc_score(g.y, g[m]) for m in ["B2"] + combos}
        cm = pd.Series({m: auc[m] for m in combos})
        b_rows.append({"panel": "b", "group": st, "method": "pair memory", "mean": auc["B2"], "n": n})
        b_rows.append({"panel": "b", "group": st, "method": "TabPFN", "mean": auc[tab], "n": n})
        b_rows.append({"panel": "b", "group": st, "method": "16 combinations", "mean": cm.mean(),
                       "lo": cm.min(), "hi": cm.max(), "n": n})
    data = pd.DataFrame(a_rows + b_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    data.drop(columns="sets").to_csv(OUT / "fig_baselines_data.csv", index=False)
    print(data.drop(columns="sets").round(3).to_string(index=False))

    # ---- drawing
    fig = plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], left=0.165, right=0.985,
                          top=0.92, bottom=0.165, wspace=0.62)
    axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    sty = {"protein strength": dict(c=GREY1, m="s", ms=4.6), "pair memory": dict(c=GREY2, m="D", ms=4.4),
           "TabPFN": dict(c=BLUE_DOT, m="o", ms=5.0), "16 combinations": dict(c=BLUE_DOT, m="|", ms=8)}

    def draw(ax, rows, groups, group_names, xlim, order, header=False):
        """One row per method. `header`: group titles above their block instead of left of the axis."""
        yticks, ylabels, y = [], [], 0.0
        for gi, grp in enumerate(groups):
            sub = rows[rows.group == grp].set_index("method")
            if header:
                ax.text(xlim[0], y - 0.15, group_names[grp], ha="left", va="bottom", fontsize=8.0,
                        fontweight="bold", linespacing=1.15)
                y += 1.15
            top = y
            for m in order[grp]:
                r = sub.loc[m]
                if m == "16 combinations":
                    ax.barh(y, r.hi - r.lo, left=r.lo, height=0.52, color=BLUE_BAND, zorder=2, lw=0)
                    ax.plot([r["mean"]] * 2, [y - 0.26, y + 0.26], "-", color=BLUE_DOT, lw=1.6, zorder=4)
                else:
                    ax.plot(r["mean"], y, sty[m]["m"], ms=sty[m]["ms"], mfc=sty[m]["c"],
                            mec="0.15", mew=0.6, zorder=5)
                yticks.append(y)
                ylabels.append(m)
                y += 1.0
            if not header:
                ax.text(-0.31, (top + y - 1) / 2, group_names[grp], transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=8.6, fontweight="bold")
            if gi < len(groups) - 1:
                ax.axhline(y - 0.5 + 0.35, color="0.88", lw=0.6, zorder=1)
            y += 0.7
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels)
        ax.set_ylim(y - 0.7, -0.7 - (1.15 if header else 0))
        ax.set_xlim(*xlim)
        ax.axvline(0.5, color="0.35", lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.grid(axis="x", color="0.94", lw=0.55, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("AUROC")

    A = data[data.panel == "a"]
    order_a = {t: ["protein strength", "pair memory", "TabPFN", "16 combinations"] for t, _ in TASKS}
    draw(axa, A, [t for t, _ in TASKS], dict(TASKS), (0.38, 1.0), order_a)
    # single test sets as small open dots (kept out of the CSV)
    sets_map = {(r.group, r.method): r.sets for r in A.itertuples()}
    ymap = {}
    for tick, lab in zip(axa.get_yticks(), axa.get_yticklabels()):
        ymap.setdefault(lab.get_text(), []).append(tick)
    for (grp, m), vals in sets_map.items():
        if not vals:
            continue
        yy = ymap[m][[t for t, _ in TASKS].index(grp)]
        for v in vals:
            axa.plot(v, yy, "o", ms=2.3, mfc="none", mec=sty[m]["c"], mew=0.6, alpha=0.9, zorder=3)

    B = data[data.panel == "b"]
    names_b = {g: f"{lab}\n{int(B[B.group == g].n.iloc[0])} test pairs"
               for g, lab in (("unanimous", "Unanimous in training"), ("mixed", "Mixed in training"))}
    order_b = {t: ["pair memory", "TabPFN", "16 combinations"] for t in ["unanimous", "mixed"]}
    draw(axb, B, ["unanimous", "mixed"], names_b, (0.58, 1.0), order_b, header=True)
    # panel tags in figure coordinates (the two panels have different label widths)
    fig.text(0.012, 0.955, "(a)", fontsize=9.5, fontweight="bold", va="center")
    fig.text(axb.get_position().x0 - 0.135, 0.955, "(b)", fontsize=9.5, fontweight="bold", va="center")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_baselines.{ext}", bbox_inches="tight")
    print(f"[out] {OUT}/fig_baselines.png / .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
