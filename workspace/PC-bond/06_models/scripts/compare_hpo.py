"""五种超参检索策略的对照表（与第 4 章同一套定义）。

五个策略
--------
`nosearch`（不检索，默认超参，作对照）、`random`（RandomizedSearchCV）、
`grid`（GridSearchCV，候选网格上限 32）、`bayes`（OptunaSearchCV + 无 torch 的高斯过程
采样器）、`optuna`（OptunaSearchCV + TPE）。与论文第 4 章 HPO 对比表完全同义。

数据来源
--------
`bayes` 在 `06_models/summary.csv`（主网格，176 行 = 4 档 × 11 套 × 4 模型）；
其余四策略在 `06_models/hpo/<strategy>/summary.csv`，同口径同参数（30 trials）。

口径
----
所有策略共用：同一套划分、同一份共识特征、同一 `--trials 30`、同一随机种子；
差别只在"如何挑超参"。每格是 4 档 × 5 套 × 4 模型的均值，因此比的是**策略**，
不是某个具体配置。`Δ vs bayes` 为配对差（同一 cond/split/set/model 上相减后再平均）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
MAIN = WS / "06_models" / "summary.csv"
HPO = WS / "06_models/hpo"
OUT = HPO / "table_hpo.csv"
STRATS = ["nosearch", "random", "grid", "bayes", "optuna"]
SPLITS = {"batch_cv": "批次泛化", "source_cv": "来源泛化", "pair_key_strict": "蛋白泛化"}
MET = [("auc", "AUC", 3), ("acc", "ACC", 3), ("mcc", "MCC", 3),
       ("f1w", "F1w", 3), ("top1", "top1", 3), ("kendall_b", "τb", 3),
       ("kendall_b_n3", "τb(n>2)", 3), ("top1_n3", "top1(n>2)", 3)]


def load() -> pd.DataFrame:
    parts = []
    for s in STRATS:
        p = MAIN if s == "bayes" else HPO / s / "summary.csv"
        if not p.exists():
            print(f"[skip] {s}: {p} 不存在")
            continue
        d = pd.read_csv(p, encoding="utf-8-sig")
        d["strategy"] = s
        parts.append(d)
    if not parts:
        raise SystemExit("没有任何策略的结果")
    d = pd.concat(parts, ignore_index=True)
    # 同一 (strategy, cond, split, set, model) 只保留一行，防止重跑叠加
    key = ["strategy", "cond", "split", "set", "model"]
    d = d.drop_duplicates(subset=key, keep="last")
    return d


def main() -> int:
    d = load()
    have = [s for s in STRATS if s in set(d.strategy)]
    print("策略:", have)
    print("每策略行数:", d.groupby("strategy").size().to_dict())

    rows = []
    for sp, spn in SPLITS.items():
        for s in have:
            g = d[(d.split == sp) & (d.strategy == s)]
            if not len(g):
                continue
            for m in ("__all__", "rf", "svm", "xgb_noimp", "tabpfn_noimp"):
                q = g if m == "__all__" else g[g.model == m]
                if not len(q):
                    continue
                r = {"泛化": spn, "split": sp, "策略": s, "模型": m, "n": len(q)}
                for c, _, _ in MET:
                    r[c] = float(q[c].mean()) if c in q else np.nan
                rows.append(r)
    t = pd.DataFrame(rows)

    # 配对差：同一 cond/split/set/model 上 与 bayes 相减
    if "bayes" in have:
        base = d[d.strategy == "bayes"].set_index(["cond", "split", "set", "model"])
        for c, _, _ in MET:
            t[f"d_{c}"] = np.nan
        for i, r in t.iterrows():
            if r["策略"] == "bayes":
                continue
            g = d[(d.strategy == r["策略"]) & (d.split == r["split"])]
            if r["模型"] != "__all__":
                g = g[g.model == r["模型"]]
            k = g.set_index(["cond", "split", "set", "model"]).index
            k = k.intersection(base.index)
            if not len(k):
                continue
            for c, _, _ in MET:
                t.at[i, f"d_{c}"] = float((g.set_index(["cond", "split", "set", "model"])
                                           .loc[k, c] - base.loc[k, c]).mean())

    t.to_csv(OUT, index=False, encoding="utf-8-sig")

    md = ["# 五种超参检索策略对照\n",
          "每格为该策略在「4 特征档 × 5 套划分 × 该模型」上的均值；"
          "Δ 为与 bayes 的配对差（同一配置上相减）。\n"]
    for sp, spn in SPLITS.items():
        s = t[(t.split == sp) & (t.模型 == "__all__")]
        if not len(s):
            continue
        md.append(f"\n## {spn}（{len(s)} 种策略）\n")
        hdr = "| 策略 | AUC | ACC | MCC | F1w | top1 | τb | τb(n>2) | ΔAUC | Δτb | Δτb(n>2) |"
        md.append(hdr + "\n|---|---|---|---|---|---|---|---|---|---|---|")
        for r in s.itertuples():
            if r.策略 == "bayes":
                d1 = d2 = d3 = "—"          # 基准自身无配对差
            else:
                d1, d2, d3 = (f"{r.d_auc:+.4f}", f"{r.d_kendall_b:+.4f}",
                              f"{r.d_kendall_b_n3:+.4f}")
            md.append(f"| {r.策略} | {r.auc:.3f} | {r.acc:.3f} | {r.mcc:+.3f} | "
                      f"{r.f1w:.3f} | {r.top1:.3f} | {r.kendall_b:+.3f} | "
                      f"{r.kendall_b_n3:+.3f} | {d1} | {d2} | {d3} |")

        # 逐模型矩阵：策略差异在模型之间方向相反，均值会互相抵消，必须分开看
        for col, lab in (("auc", "AUC"), ("kendall_b_n3", "τb(n>2)")):
            md.append(f"\n### {spn} · 逐模型 {lab}\n")
            md.append("| 策略 | RF | SVM | XGB | TabPFN |")
            md.append("|---|---|---|---|---|")
            for st in have:
                cells = []
                for m in ("rf", "svm", "xgb_noimp", "tabpfn_noimp"):
                    q = t[(t.泛化 == spn) & (t.策略 == st) & (t.模型 == m)]
                    cells.append(f"{float(q[col].iloc[0]):+.3f}" if len(q) else "—")
                md.append(f"| {st} | " + " | ".join(cells) + " |")
    (HPO / "table_hpo.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n" + "\n".join(md))
    print(f"\n[out] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
