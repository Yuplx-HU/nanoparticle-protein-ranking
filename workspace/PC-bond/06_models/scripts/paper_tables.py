"""生成论文用的表 1–4 与逐套附表（Markdown + CSV）。

表的结构（为什么这么分）
------------------------
表 1  判别力：AUC / ACC / F1w / MCC。按**套**平均 —— 每套是一个独立测试集，
      这些指标在测试集行上算，套间平均是标准做法，不需要批加权。
表 2  排序·混合口径：top1 / down1 / τb / ρ。**按批加权**，并同栏给出随机线与
      n=2 占比 —— 混合口径的随机线随批组成变（0.354 / 0.405 / 0.458），
      不给随机线，三个 split 之间无法比较。
表 3  排序·分层：n=2 与 n>2 各自一套指标。n=2 层 down1=1−top1、τb=ρ=2·top1−1，
      为免误读只保留 top1 与 τb；n>2 层四个指标都列。
附表   逐套明细：来源泛化的套间差异极大（批内判别力逐套 0.47–0.77），
      汇总值会掩盖它，必须给逐套。

改口径要同步的地方
------------------
`summary.csv` 由 `06_models/scripts/train_grid.py` 写出，列名 change 会同时影响
`summarize_grid.py` 与 `summarize_strata.py`，三处要一起改。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SRC = WS / "06_models" / "summary.csv"
OUT = WS / "06_models" / "tables"
SPLITS = {"pair_key_strict": "蛋白泛化", "batch_cv": "批次泛化", "source_cv": "来源泛化"}
CONDS = {"c08": "8", "c12": "11–12", "c16": "16", "c20": "20"}
MODELS = {"rf": "RF", "svm": "SVM", "xgb_noimp": "XGB", "tabpfn_noimp": "TabPFN"}


def pw(g: pd.DataFrame, col: str, ncol: str) -> float:
    """按批加权：Σ(值×批数)/Σ批数。对 0-1 指标与逐批统计量都是精确的。"""
    n = g[ncol].to_numpy(float)
    return float(np.nansum(g[col].to_numpy(float) * n) / n.sum()) if n.sum() else np.nan


def md(df: pd.DataFrame, caption: str, note: str | None = None) -> str:
    cols = list(df.columns)
    lines = [f"**{caption}**", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    if note:
        lines += ["", note]
    return "\n".join(lines) + "\n"


def t1(d: pd.DataFrame) -> str:
    out = []
    for sp, name in SPLITS.items():
        s = d[d.split == sp]
        for cond in CONDS:
            for m, mn in MODELS.items():
                g = s[(s.cond == cond) & (s.model == m)]
                if not len(g):
                    continue
                f = lambda c: (f"{g[c].mean():.3f}±{g[c].std(ddof=1):.3f}"
                               if len(g) > 1 else f"{g[c].mean():.3f}")
                out.append({"泛化": name, "特征数": CONDS[cond], "模型": mn,
                            "AUC": f("auc"), "ACC": f("acc"),
                            "Prec": f("prec"), "Rec": f("rec"), "Spec": f("spec"),
                            "F1w": f("f1w"), "F1m": f("f1m"), "MCC": f("mcc"),
                            "特征集": cond})
    t = pd.DataFrame(out).drop(columns=["特征集"])
    return md(t, "表 1  判别力（均值±套间标准差，8 个指标）",
              "批次/来源泛化各 5 套、蛋白泛化 1 套。指标在各自独立测试集上计算，"
              "按套平均；套间标准差反映**划分**波动，不是样本标准误。"
              "Specificity 由混淆矩阵恒等式从 prec/rec 与类别计数反算，与论文分类表逐位吻合。"
              "Prec/Rec/Spec 需并排读：rec≈0 且 spec=1 表示对全部样本判负（单类退化），"
              "不是「特异度完美」。")


def t2(d: pd.DataFrame) -> str:
    out = []
    for sp, name in SPLITS.items():
        for cond in CONDS:
            for m, mn in MODELS.items():
                g = d[(d.split == sp) & (d.cond == cond) & (d.model == m)]
                if not len(g):
                    continue
                nb = int(g.n_batch.sum())
                n2 = int(g.n_batch_n2.sum())
                out.append({"泛化": name, "特征数": CONDS[cond], "模型": mn,
                            "top1": f"{pw(g,'top1','n_batch'):.3f}",
                            "down1": f"{pw(g,'down1','n_batch'):.3f}",
                            "τb": f"{pw(g,'kendall_b','n_batch'):+.3f}",
                            "ρ": f"{pw(g,'spearman_rho','n_batch'):+.3f}",
                            "随机 top1": f"{pw(g,'random_top1','n_batch'):.3f}",
                            "批数": nb, "n=2 占比": f"{n2/nb:.0%}"})
    return md(pd.DataFrame(out), "表 2  排序指标（全部批混合，按批加权）",
              "随机 top1 是该批组成下 1/n 的批加权均值，**不是 0.5**；三行泛化之间"
              "的 top1 不可直接比大小，要看它减随机线的差额。τb 的随机期望恒为 0，"
              "是唯一可跨泛化直接比较的列。")


def t3(d: pd.DataFrame) -> str:
    out = []
    for sp, name in SPLITS.items():
        for cond in CONDS:
            for m, mn in MODELS.items():
                g = d[(d.split == sp) & (d.cond == cond) & (d.model == m)]
                if not len(g):
                    continue
                out.append({"泛化": name, "特征数": CONDS[cond], "模型": mn,
                            "n2 批数": int(g.n_batch_n2.sum()),
                            "n2 top1": f"{pw(g,'top1_n2','n_batch_n2'):.3f}",
                            "n2 τb": f"{pw(g,'kendall_b_n2','n_batch_n2'):+.3f}",
                            "n>2 批数": int(g.n_batch_n3.sum()),
                            "n>2 top1": f"{pw(g,'top1_n3','n_batch_n3'):.3f}",
                            "n>2 down1": f"{pw(g,'down1_n3','n_batch_n3'):.3f}",
                            "n>2 τb": f"{pw(g,'kendall_b_n3','n_batch_n3'):+.3f}",
                            "n>2 ρ": f"{pw(g,'spearman_rho_n3','n_batch_n3'):+.3f}"})
    return md(pd.DataFrame(out), "表 3  排序指标按批规模分层（按批加权）",
              "n=2 层只有一个对子，`down1 = 1−top1`、`τb = ρ = 2·top1−1`，故只列两项。"
              "n>2 的随机 top1：批次 0.286、来源 0.280、蛋白 0.250。")


def app(d: pd.DataFrame) -> str:
    out = []
    for sp, name in SPLITS.items():
        for cond in CONDS:
            for st in sorted(d[d.split == sp].set.unique()):
                g = d[(d.split == sp) & (d.cond == cond) & (d.set == st)]
                if not len(g):
                    continue
                out.append({"泛化": name, "套": st, "特征数": CONDS[cond],
                            "AUC": f"{g.auc.mean():.3f}", "ACC": f"{g.acc.mean():.3f}",
                            "MCC": f"{g.mcc.mean():.3f}",
                            "top1": f"{pw(g,'top1','n_batch'):.3f}",
                            "τb": f"{pw(g,'kendall_b','n_batch'):+.3f}",
                            "n>2 τb": f"{pw(g,'kendall_b_n3','n_batch_n3'):+.3f}",
                            "批数": int(g.n_batch.sum())})
    return md(pd.DataFrame(out), "附表  逐套明细（四个模型均值）",
              "来源泛化的套间差异远大于特征档之间的差异，汇总值必须配这张表一起看。")


def main() -> int:
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    OUT.mkdir(parents=True, exist_ok=True)
    # 正文用图 1/图 2 承载；这里只留附录需要的三张精确数值表。
    # 逐套明细不再单独出表 —— 图 1/图 2 的浅色散点已经给出每一套的实测值，
    # 再排一张 48 行的表是重复信息。
    parts = [t1(d), t3(d)]
    body = "# 附录表（精确数值，供正文引用与作图复核）\n\n" + "\n\n---\n\n".join(parts)
    (OUT / "tables_appendix.md").write_text(body, encoding="utf-8")

    # 同时落 CSV，便于直接做图
    for nm, df in (("t1_clf", d.groupby(["split", "cond", "model"])
                    [["auc", "acc", "f1w", "mcc"]].agg(["mean", "std"])),
                   ("t2_rank_mixed", d.groupby(["split", "cond", "model"])
                    [["top1", "down1", "kendall_b", "spearman_rho",
                      "random_top1", "n_batch"]].mean()),
                   ("t3_rank_strat", d.groupby(["split", "cond", "model"])
                    [["top1_n2", "kendall_b_n2", "top1_n3", "down1_n3",
                      "kendall_b_n3", "spearman_rho_n3",
                      "n_batch_n2", "n_batch_n3"]].mean()),
                   ):
        df.to_csv(OUT / f"{nm}.csv", encoding="utf-8-sig")
    print(body[:1500])
    print(f"\n[out] {OUT}/tables_appendix.md + t1–t3 csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
