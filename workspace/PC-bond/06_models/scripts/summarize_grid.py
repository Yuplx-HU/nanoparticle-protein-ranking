"""把 `06_models/summary.csv` 汇总成可读的表。

三张表，各答一个问题：
    A 判别力：AUC / ACC / F1w / MCC，按 split × cond × model 汇总（跨套均值 ± 套间 std）
    B 排序力：top1 / τb / ρ，净得分口径，分「全部批 / n=2 / n≥3」

表格同时落 CSV，单位是「套」：每格是 5 套（蛋白泛化 1 套）上的均值，括号内为套间 std。
std 是**划分间的离散**，不是样本标准误 —— 换一套划分换一批测试批，本来就该有波动。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SRC = WS / "06_models" / "summary.csv"
OUT = WS / "06_models"

CLF = ["auc", "acc", "f1w", "f1m", "mcc", "prec", "rec"]
RANK = ["top1", "down1", "kendall_b", "spearman_rho"]
SCOPE = ["", "_n2", "_n3"]


def fmt(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """均值 (std) 合并成一列，便于直接贴进文档。"""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        m, s = df[(c, "mean")], df[(c, "std")]
        out[c] = [f"{a:.3f} ({b:.3f})" if not np.isnan(b) else f"{a:.3f}"
                  for a, b in zip(m, s)]
    return out


def agg(d: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    return d.groupby(by)[cols].agg(["mean", "std"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    a = ap.parse_args()
    d = pd.read_csv(a.src, encoding="utf-8-sig")
    if not len(d):
        print("空表"); return 1

    order = ["pair_key_strict", "batch_cv", "source_cv"]
    d["split"] = pd.Categorical(d["split"], [s for s in order if s in set(d.split)],
                                ordered=True)
    d = d.sort_values(["split", "cond", "set", "model"])
    n_sets = d.groupby("split", observed=True)["set"].nunique()

    print(f"共 {len(d)} 行 | " + " / ".join(f"{k}: {v} 套" for k, v in n_sets.items()))

    # ── 特征数（每套筛一次，五折共用）──
    nf = d.groupby(["split", "cond"], observed=True).n_feat.agg(
        lambda v: "/".join(str(int(x)) for x in sorted(v.unique())))
    print("\n════ 特征数（按套列出，不是平均）════")
    print(nf.unstack(0).to_string())

    # ── A 判别力 ──
    print("\n\n════ A 判别力：split × cond × model（跨套均值，括号为套间 std）════")
    for split in d.split.cat.categories:
        s = d[d.split == split]
        t = fmt(agg(s, CLF, ["cond", "model"]), CLF)
        print(f"\n-- {split}（{n_sets[split]} 套）--")
        print(t.unstack(0).round(3).to_string())

    # ── B 排序（净得分）──
    cols = [f"{c}{sc}" for sc in SCOPE for c in RANK]
    print("\n\n════ B 排序（净得分）：全部批 / n=2 / n≥3 ════")
    for split in d.split.cat.categories:
        s = d[d.split == split]
        t = fmt(agg(s, ["top1", "kendall_b", "top1_n3", "kendall_b_n3",
                        "top1_n2", "kendall_b_n2"], ["cond", "model"]),
                ["top1", "kendall_b", "top1_n3", "kendall_b_n3", "top1_n2", "kendall_b_n2"])
        print(f"\n-- {split} --")
        print(t.unstack(0).round(3).to_string())

    # ── 随机线 ──
    print("\n════ 随机基线 top1（1/n 的批均值）════")
    print(d.groupby(["split", "cond"], observed=True)[["random_top1", "random_top1_n3"]]
          .mean().round(3).unstack(0).to_string())

    # ── 落盘 ──
    for tag, cols_ in (("clf", CLF), ("rank_net", RANK + [f"{c}{s}" for s in SCOPE[1:] for c in RANK])):
        have = [c for c in cols_ if c in d.columns]
        agg(d, have, ["split", "cond", "model"]).to_csv(
            OUT / f"table_{tag}.csv", encoding="utf-8-sig")
    print(f"\n[out] {OUT}/table_clf.csv / table_rank_net.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
