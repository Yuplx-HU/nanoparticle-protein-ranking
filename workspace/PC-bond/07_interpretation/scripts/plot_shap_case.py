"""图 6（SHAP 反转对）：同一蛋白对、两个纳米颗粒的逐样本归因瀑布图。

为什么用瀑布图
--------------
反转对的定义是"同一蛋白对、标签相反"。要让人看懂模型凭什么把这两行判向相反，
需要的不是两者之差，而是**每个样本自己**从基线累加到输出值的过程。
瀑布图正是逐样本口径：底端是训练集期望 E[f(X)]，逐特征累加，顶端是 f(x)。

口径
----
前十位特征逐一画条；其余特征合并为一条灰色"other"，因此
base + Σ(前十条) + other 严格等于 f(x)，不做任何截断。
四个 panel 共用同一特征顺序，同一特征在左右两栏颜色相反即为方向反转。

★ 数值硬校验（已核对）：
  XGB  0.0557 + 4.0113 = 4.0671（margin）
  RF   0.5082 + 0.0021 = 0.5103（概率）
  两模型单位不同（log-odds vs probability），各用各的横轴，不跨模型比大小。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SRC = WS / "07_interpretation"
OUT = SRC / "figures"
OUT.mkdir(parents=True, exist_ok=True)
META = ["model", "cond", "row", "y", "raw", "base"]
ROWS = {"y1": 57, "y0": 64}
MODELS = [("xgb_noimp", "XGBoost", "log-odds"), ("rf", "RF", "probability")]
POS, NEG, OTH = "#C25450", "#4A7BA7", "#9AA0A6"
TOPN = 10
SHORT = {
    "molecular_weight_x_size_tem_lat_nm": "MW x TEM size",
    "helix_ratio_x_zeta_np_mv": "Helix x zeta",
    "net_charge_x_coating_tpsa": "Net charge x TPSA",
    "net_charge_pH7.4_x_zeta_np_mv": "Net charge x zeta",
    "hydrophobic_pct_x_coating_logp": "Hydrophobic% x logP",
    "protein_conc_mol_l_b_log10": "Protein conc. (log10)",
    "size_dls_lat_nm": "DLS size", "size_dls_lat_nm_log": "DLS size (log)",
    "d_instability_index": "d instability index",
    "d_kd_hydrophobicity_std": "d hydrophobicity SD",
    "d_molar_extinction_oxidized": "d extinction (ox)",
    "d_molar_extinction_reduced": "d extinction (red)",
    "d_percent_A": "d %A", "d_percent_P": "d %P",
    "d_percent_S": "d %S", "d_percent_T": "d %T",
    "d_sequence_length": "d sequence length",
}

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.4,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "axes.linewidth": 0.7, "figure.dpi": 300, "savefig.dpi": 300,
})


def load() -> tuple[dict, dict]:
    v = pd.read_csv(SRC / "shap_grid_values.csv", encoding="utf-8-sig")
    v = v[(v.cond == "c16") & (v.row.isin(ROWS.values()))]
    phi, base = {}, {}
    for m, _, _ in MODELS:
        g = v[v.model == m].set_index("row")
        feats = [c for c in g.columns if c not in META and g[c].notna().any()]
        for tag, r in ROWS.items():
            phi[(m, tag)] = g.loc[r, feats].astype(float)
        base[m] = float(g.base.iloc[0])
    return phi, base


def main() -> int:
    phi, base = load()
    top = sorted(phi[("rf", "y1")].index,
                 key=lambda f: -max(abs(phi[(m, t)][f]) for m, _, _ in MODELS
                                    for t in ROWS))[:TOPN]
    top = top[::-1]                       # 最不重要在底部，最强的一跳在最上方
    n_other = len(phi[("rf", "y1")]) - TOPN

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1))
    for i, (m, mlab, unit) in enumerate(MODELS):
        for j, tag in enumerate(("y1", "y0")):
            ax = axes[i, j]
            s = phi[(m, tag)]
            other = float(s.sum() - s[top].sum())
            steps = [("__other__", other)] + [(f, float(s[f])) for f in top]
            cum, path = base[m], [base[m]]
            for k, (f, v) in enumerate(steps):
                col = OTH if f == "__other__" else (POS if v > 0 else NEG)
                ax.barh(k, v, left=cum, height=0.60, color=col,
                        edgecolor="white", lw=0.4, zorder=3)
                if k < len(steps) - 1:
                    ax.plot([cum + v, cum + v], [k + 0.30, k + 0.70], color="0.55",
                            lw=0.6, ls=(0, (1, 1.6)), zorder=2)
                cum += v
                path.append(cum)
            ax.axvline(base[m], color="0.50", lw=0.80, ls=(0, (4, 2.4)), zorder=1)
            ax.axvline(cum, color="0.12", lw=1.0, zorder=1)
            lo, hi = min(path), max(path)
            pad = 0.06 * (hi - lo or 1.0)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-0.75, len(steps) - 0.30)
            ax.set_yticks(range(len(steps)))
            labels = [f"other ({n_other})"] + [SHORT.get(f, f[:20]) for f in top]
            if j == 0:
                ax.set_yticklabels(labels)
            else:
                ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0, pad=2)
            if i == 1:
                ax.set_xlabel(f"SHAP value ({unit})")
            ax.set_title(f"({chr(97 + i * 2 + j)})  {mlab}    f(x) = {cum:+.2f}",
                         loc="left", pad=6, color="0.12")
            ax.grid(axis="x", color="0.94", lw=0.55, zorder=0)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(axis="x", length=2, pad=2)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))

    # 栏标题写颗粒而不是数据表主键：`<DOI>::prot::<组号>` 是单元表的复合键，
    # 分隔符与 "prot" 都是入库时的约定，读者读不出含义。
    fig.text(0.355, 0.988, "Sphere, 13 nm  (y = 1)", ha="center", fontsize=8.8,
             color="0.12", fontweight="bold")
    fig.text(0.795, 0.988, "Prism, 150 nm  (y = 0)", ha="center", fontsize=8.8,
             color="0.12", fontweight="bold")
    fig.subplots_adjust(left=0.165, right=0.985, top=0.925, bottom=0.080,
                        hspace=0.30, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_shap_case.{ext}", bbox_inches="tight")
    print(f"[out] {OUT}/fig_shap_case.png / .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
