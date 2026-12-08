"""图 5（SHAP 全局归因）：四档特征 × 两个模型。

两个 panel 各答一件事，互不重叠
------------------------------
(a) 哪些特征占了归因份额、随特征档如何进退。四档特征严格嵌套（c08 ⊂ c12 ⊂ c16 ⊂ c20，
    每次新增 4 个），所以热图天然呈阶梯形：白格 = 该档未选入该特征，不是 share 为 0。
(b) 份额落在蛋白差分（delta）、NP×蛋白交互（cross）、原始量（raw）哪一类。
    三组之和恒为 1，所以堆叠条读完即整。

图内不放任何解释性文字：白格含义、随机水平、★ 的含义一律写进图注。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

WS = Path(__file__).resolve().parents[2]
SRC = WS / "07_interpretation" / "shap_grid_summary.csv"
OUT = WS / "07_interpretation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CONDS = ["c08", "c12", "c16", "c20"]
CLAB = ["8", "10–12", "16", "20"]
MODELS = ["rf", "xgb_noimp"]
CORE = "molecular_weight_x_size_tem_lat_nm"

SHORT = {
    "molecular_weight_x_size_tem_lat_nm": "MW x TEM size",
    "molecular_weight_x_temperature": "MW x temperature",
    "helix_ratio_x_zeta_np_mv": "Helix x zeta",
    "net_charge_pH7.4_x_zeta_np_mv": "Net charge x zeta",
    "net_charge_x_coating_tpsa": "Net charge x TPSA",
    "hydrophobic_pct_x_coating_logp": "Hydrophobic% x logP",
    "gravy_x_size_tem_lat_nm": "GRAVY x TEM size",
    "protein_conc_mol_l_b_log10": "Protein conc. (log10)",
    "size_dls_lat_nm": "DLS size",
    "size_dls_lat_nm_log": "DLS size (log)",
    "size_tem_lat_nm": "TEM size",
    "zeta_np_mv": "zeta potential",
    "d_charge_density_pH5.6": "d charge density (pH 5.6)",
    "d_instability_index": "d instability index",
    "d_kd_hydrophobicity_std": "d hydrophobicity SD",
    "d_molar_extinction_oxidized": "d extinction (ox)",
    "d_molar_extinction_reduced": "d extinction (red)",
    "d_percent_A": "d %A", "d_percent_P": "d %P",
    "d_percent_S": "d %S", "d_percent_T": "d %T",
    "d_sequence_length": "d sequence length",
}
GC = {"delta": "#7A9CC6", "cross": "#C0765A", "raw": "#6F9E7B"}

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.2,
    "axes.linewidth": 0.7, "figure.dpi": 300, "savefig.dpi": 300,
})


def short(f: str) -> str:
    return SHORT.get(f, f[:24])


def main() -> int:
    s = pd.read_csv(SRC, encoding="utf-8-sig")
    sets = {}
    for c in CONDS:
        sets[c] = json.loads((WS / "05_selected" / c / "pair_key_strict" /
                             "set_3" / "selected.json").read_text(encoding="utf-8"))["selected"]
    entry = {f: min(i for i, c in enumerate(CONDS) if f in sets[c])
             for c in CONDS for f in sets[c]}
    mean_share = s.groupby("feature").share.mean().to_dict()
    feats = sorted(entry, key=lambda f: (entry[f], -mean_share[f]))

    cols = [(c, m) for c in CONDS for m in MODELS]
    M = np.full((len(feats), len(cols)), np.nan)
    for j, (c, m) in enumerate(cols):
        g = s[(s.cond == c) & (s.model == m)].set_index("feature")
        for i, f in enumerate(feats):
            if f in g.index:
                M[i, j] = g.loc[f, "share"]

    fig = plt.figure(figsize=(9.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0],
                          left=0.175, right=0.985, top=0.885, bottom=0.145,
                          wspace=0.34)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    # ── (a) 阶梯热图 ────────────────────────────────────────────────────
    norm = Normalize(vmin=-0.035, vmax=0.35)   # 低端留底色，与"未入模"白格区分
    cmap = plt.get_cmap("Blues")
    for i in range(len(feats)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                axA.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                            facecolor="white", edgecolor="#D8DBDE",
                                            lw=0.5, zorder=1))
            else:
                axA.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                            facecolor=cmap(norm(M[i, j])),
                                            edgecolor="white", lw=0.6, zorder=1))
                if M[i, j] >= 0.20:
                    axA.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center",
                             fontsize=6.3, color="white" if M[i, j] > 0.22 else "0.25",
                             fontweight="bold", zorder=2)
    for i, f in enumerate(feats):
        gp = "delta" if f.startswith("d_") else ("cross" if "_x_" in f or " x " in f else "raw")
        axA.add_patch(plt.Rectangle((-1.30, i - 0.5), 0.20, 1, facecolor=GC[gp],
                                    edgecolor="none", clip_on=False, zorder=2))
    for k in range(1, 4):
        i0 = sum(1 for f in feats if entry[f] < k)
        axA.plot([-0.5, len(cols) - 0.5], [i0 - 0.5, i0 - 0.5],
                 color="0.35", lw=0.7, ls=(0, (3, 2)), zorder=3)
    axA.set_xlim(-1.35, len(cols) - 0.5)
    axA.set_ylim(len(feats) - 0.5, -0.5)
    axA.set_xticks(range(len(cols)))
    axA.set_xticklabels(["RF", "XGB"] * 4, fontsize=7)
    axA.set_yticks(range(len(feats)))
    axA.set_yticklabels([("★ " if f == CORE else "") + short(f) for f in feats])
    for k in range(4):
        axA.text(k * 2 + 0.5, -0.95, CLAB[k], ha="center", va="bottom",
                 fontsize=7.8, color="0.15", fontweight="bold")
    axA.set_title("(a)  Attribution share (% of total |phi|)", loc="left", pad=20)
    for sp in axA.spines.values():
        sp.set_visible(False)
    axA.tick_params(length=0)

    # ── (b) 三组份额堆叠 ────────────────────────────────────────────────
    x = np.arange(len(cols))
    bottom = np.zeros(len(cols))
    for gp in ("delta", "cross", "raw"):
        v = np.array([s[(s.cond == c) & (s.model == m) & (s.group == gp)].share.sum()
                      for c, m in cols])
        axB.bar(x, v, bottom=bottom, width=0.66, color=GC[gp], edgecolor="white",
                lw=0.6, label=gp)
        for j, (b0, vj) in enumerate(zip(bottom, v)):
            if vj > 0.10:
                axB.text(j, b0 + vj / 2, f"{vj:.0%}", ha="center", va="center",
                         fontsize=6.5, color="white", fontweight="bold")
        bottom += v
    axB.set_xticks(x)
    axB.set_xticklabels(["RF", "XGB"] * 4, fontsize=6.4)
    for k in range(4):
        axB.text(k * 2 + 0.5, 1.045, CLAB[k], ha="center", va="bottom",
                 fontsize=7.8, color="0.15", fontweight="bold",
                 transform=axB.get_xaxis_transform())
    axB.set_ylim(0, 1.02)
    axB.set_xlim(-0.7, len(cols) - 0.3)
    axB.set_ylabel("Share of total |phi|")
    axB.set_title("(b)  Attribution by feature family", loc="left", pad=34)
    axB.legend(ncol=3, frameon=False, fontsize=7.2, loc="lower center",
               bbox_to_anchor=(0.5, -0.105), handlelength=1.1,
               columnspacing=1.4, handletextpad=0.35)
    axB.grid(axis="y", color="0.94", lw=0.6)
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axA, fraction=0.030, pad=0.02, aspect=30)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_shap_global.{ext}", bbox_inches="tight")
    print(f"[out] {OUT}/fig_shap_global.png / .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
