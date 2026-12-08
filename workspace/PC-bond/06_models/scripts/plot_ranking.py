"""图 2：排序能力（4 个指标 × 3 个泛化 × 4 个特征档 × 4 个模型）。

四个指标覆盖"整体次序"与"首尾命中"两类：
* Kendall τb —— 全序一致性，按对子计分，对单个错位不敏感
* Spearman ρ —— 名次相关，对"位次差了多少"敏感，与 τb 互补
* Top-1 excess —— 批内最强是否被排到第一，减去 1/n 的随机期望
* Down-1 excess —— 批内最弱是否被排到最后，同样减去 1/n

哪几行分 n = 2 / n > 2 子轨
---------------------------
二元批只有一个比较对，此时 τb = ρ = 2·top-1 − 1，与 top-1 完全等价；同时"排对最强"
必然意味着"排对最弱"，故 down-1 ≡ top-1（已逐行核对，最大差 0.0）。因此 τb、ρ、
down-1 三行只画多元批，重复信息不重复画；只有 top-1 分上下子轨，因为它是唯一在两类
批上含义不同的指标：多元批考"能否排出完整次序"，二元批只考"这一对判对没有"。

下两行的零点 = 随机水平。top-1 与 down-1 的随机期望都是 1/n（批内最强/最弱被随机
排到首/末的概率），故两者共用同一个 `random_top1_n*` 基线。


按批加权而非套平均，原因见 `fig_common.agg`。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))

from fig_common import (SPLITS, panel_flat, panel_tier, layout,
                         feature_legend, load_grid, plt)

SRC = WS / "06_models" / "summary.csv"
OUT = WS / "06_models" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    d = load_grid(WS)
    for k, r in (("3", "n3"), ("2", "n2")):
        d[f"exc_top{k}"] = d[f"top1_{r}"] - d[f"random_top1_{r}"]
        d[f"exc_dn{k}"] = d[f"down1_{r}"] - d[f"random_top1_{r}"]

    fig = plt.figure(figsize=(7.2, 6.55))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.0, 1.0, 1.5, 1.0],
                          left=0.152, right=0.990, top=0.888, bottom=0.108,
                          wspace=0.135, hspace=0.30)
    axes = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(4)]

    for j, (sp, _, _) in enumerate(SPLITS):
        s = d[d.split == sp]
        panel_flat(axes[0][j], s, "kendall_b_n3", "n_batch_n3", 0.0, j == 0)
        panel_flat(axes[1][j], s, "spearman_rho_n3", "n_batch_n3", 0.0, j == 0)
        panel_tier(axes[2][j], s, "exc_top3", "n_batch_n3",
                   "exc_top2", "n_batch_n2", j == 0)
        panel_flat(axes[3][j], s, "exc_dn3", "n_batch_n3", 0.0, j == 0)

    layout(fig, axes,
           titles=[f"{name}\n({nset})" for _, name, nset in SPLITS],
           row_labels=["Kendall $\\tau_b$\n(n > 2 batches)",
                       "Spearman $\\rho$\n(n > 2 batches)",
                       "Top-1 excess\n(over chance)",
                       "Down-1 excess\n(n > 2 batches)"])

    feature_legend(fig, 0.255, 0.006)
    h2 = [Line2D([], [], marker="o", ls="none", ms=4.2, mfc="0.55", mec="0.2",
                 label="n > 2"),
          Line2D([], [], marker="o", ls="none", ms=3.9, mfc="white", mec="0.2",
                 mew=0.9, label="n = 2")]
    fig.legend(handles=h2, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.775, 0.006), handletextpad=0.4,
               columnspacing=1.3)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_rank_grid.{ext}", bbox_inches="tight")
    print(f"[out] {OUT}/fig_rank_grid.png / .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
