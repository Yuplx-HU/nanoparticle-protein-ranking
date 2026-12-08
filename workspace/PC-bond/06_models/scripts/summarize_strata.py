"""把排序指标拆成 n=2 / n>2 两层，并**按批加权**汇总。

为什么必须加权
--------------
各套的二元批数量极不均：`source_cv/set_1` 只有 1 个 n=2 批，`set_4` 有 37 个。
若先按套求均值、再对 5 套取平均，set_1 那一个批会拿到和 set_4 的 37 个批同样的
权重，`top1_n2` 就会被单点主导（判对即 1.000、判错即 0.000）。

正确做法是把所有套的批混在一起算：

    pooled_top1 = Σ(top1_i × n_i) / Σ(n_i)

因为 top1 / down1 是逐批 0-1 指标、τb / ρ 是逐批统计量，这个加权对四者都精确
等于"把所有批拼起来求均值"，不是近似。

n=2 层的冗余关系（可直接由 top1 推出，表中仍列出以便核对）
--------------------------------------------------------
    down1 = 1 − top1          （二元批只有一个对子：头部对⇔尾部对）
    τb = ρ = 2·top1 − 1       （一个观测两参数，二者同构）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SRC = WS / "06_models" / "summary.csv"
OUT = WS / "06_models"
SPLITS = ["pair_key_strict", "batch_cv", "source_cv"]


def pooled(g: pd.DataFrame, col: str, ncol: str) -> float:
    n = g[ncol].to_numpy(float)
    return float(np.nansum(g[col].to_numpy(float) * n) / n.sum()) if n.sum() else np.nan


def build(d: pd.DataFrame, split: str) -> pd.DataFrame:
    s = d[d.split == split]
    rows = []
    for (cond, model), g in s.groupby(["cond", "model"], sort=True):
        rows.append({
            "cond": cond, "model": model,
            "n_feat": int(g.n_feat.max()),
            # n = 2
            "n2_batches": int(g.n_batch_n2.sum()),
            "n2_top1": pooled(g, "top1_n2", "n_batch_n2"),
            "n2_down1": pooled(g, "down1_n2", "n_batch_n2"),
            "n2_tau": pooled(g, "kendall_b_n2", "n_batch_n2"),
            "n2_rho": pooled(g, "spearman_rho_n2", "n_batch_n2"),
            # n > 2
            "n3_batches": int(g.n_batch_n3.sum()),
            "n3_top1": pooled(g, "top1_n3", "n_batch_n3"),
            "n3_down1": pooled(g, "down1_n3", "n_batch_n3"),
            "n3_tau": pooled(g, "kendall_b_n3", "n_batch_n3"),
            "n3_rho": pooled(g, "spearman_rho_n3", "n_batch_n3"),
            # 基线
            "rand_n2": pooled(g, "random_top1_n2", "n_batch_n2"),
            "rand_n3": pooled(g, "random_top1_n3", "n_batch_n3"),
        })
    return pd.DataFrame(rows)


def main() -> int:
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    for split in SPLITS:
        if split not in set(d.split):
            continue
        t = build(d, split)
        print("=" * 118)
        print(f"{split}   （按批加权；批数 = 5 套合计）")
        print("=" * 118)
        print("\n-- n = 2 --")
        a = t[["cond", "model", "n_feat", "n2_batches", "n2_top1", "n2_down1",
               "n2_tau", "n2_rho"]].copy()
        a.columns = ["档", "模型", "特征", "批数", "top1", "down1", "τb", "ρ"]
        print(a.round(3).to_string(index=False))
        print(f"随机基线 top1 = {t.rand_n2.iloc[0]:.3f}（二元批恒为 0.5）")

        print("\n-- n > 2 --")
        b = t[["cond", "model", "n3_batches", "n3_top1", "n3_down1", "n3_tau", "n3_rho"]].copy()
        b.columns = ["档", "模型", "批数", "top1", "down1", "τb", "ρ"]
        print(b.round(3).to_string(index=False))
        print(f"随机基线 top1 = {t.rand_n3.iloc[0]:.3f}")

        t.to_csv(OUT / f"strat_{split}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[out] {OUT}/strat_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
