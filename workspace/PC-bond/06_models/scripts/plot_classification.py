"""图 3：分类判别力。上两行为 ROC 与 PR 曲线，其下七行为 0.5 判定线上的单点指标。

为什么改成这样
--------------
原来八个指标都用同一套行式点图。AUROC 与 P、R 本来是被阈值切出的单点汇总，
但 AUROC 的含义是"整条打分曲线下的面积"，用曲线直接画出来比一个点更有信息；
PR 则是阈值连续变化时精确率与召回率的取舍，点图完全没有对应物。所以：
    ROC 行  ← 取代原 AUROC 行（曲线下的面积即 AUROC，数值见表 2）
    PR 行   ← 新增，画的是 P 与 R 随阈值变化的整条轨迹
ACC / P / R / SPC / F1w / F1m / MCC 仍用行式点图：它们是阈值固定在 0.5 时的
单点量，曲线无法表达"这个模型在 0.5 上把全部比较对判成负类"这类事实。

口径
----
* 曲线只用 16 个特征（主结果）。四个特征档 × 五个策略画进一张曲线图会成十几条
  线，读不出形状；特征数量的作用由表 4 与下面七行的四个点承担。
* 每个（策略 × 划分套）先各画一条，再对套取均值，最后对五种策略取均值；浅色带
  为五种策略之间的最小到最大，与点图"均值为点、极差为细线"的读法一致。
* 分数的来源是 `06_models/pred/`：按已定超参重训的最终模型在独立测试集上
  的逐对预测，重算的 AUROC 已与 summary.csv 逐行核对。
* ROC 横轴用 1 − specificity、纵轴用 recall，与其余各行的指标同名；PR 横轴
  recall、纵轴 precision，水平灰线为该任务的正例率（随机分类器的精确率水平）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "lib"))

from fig_common import (SPLITS, MODELS, panel_flat, layout, feature_legend,
                         load_grid, plt)
from matplotlib.lines import Line2D

PRED = WS / "06_models" / "pred" / "c16"
SPLIT_DIR = WS / "04_split"
OUT = WS / "06_models" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

SEARCHES = ["bayes", "grid", "random", "optuna", "nosearch"]
GRID = np.linspace(0.0, 1.0, 101)
MODEL_COLOR = {"rf": "#1F4E79", "svm": "#C0504D",
               "xgb_noimp": "#6E9E6A", "tabpfn_noimp": "#8064A2"}
MODEL_LS = {"rf": "-", "svm": "-", "xgb_noimp": "-", "tabpfn_noimp": (0, (4, 2))}

# (列名, 行标题, 随机水平的取法)；None = 不画参考线
FLAT_ROWS = [("acc", "ACC", "majority"),
             ("prec", "P", "prev"),
             ("rec", "R", "prev"),
             ("spec", "SPC", "inv_prev"),
             ("f1w", "F1$_{w}$", None),
             ("f1m", "F1$_{m}$", None),
             ("mcc", "MCC", "zero")]


def prevalence() -> dict[str, float]:
    """各泛化的正例率，按测试行数加权（同一套只取一次）。"""
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    for p in sorted(SPLIT_DIR.glob("*/set_*/**/test.csv")):
        rel = p.relative_to(SPLIT_DIR).parts
        key = rel[0] + "/" + rel[1]
        if key in den:
            continue
        y = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)["y"].to_numpy(int)
        den[key] = float(len(y))
        num[key] = float(y.sum())
    agg_n: dict[str, float] = {}
    agg_d: dict[str, float] = {}
    for key in den:
        sp = key.split("/")[0]
        agg_n[sp] = agg_n.get(sp, 0.0) + num[key]
        agg_d[sp] = agg_d.get(sp, 0.0) + den[key]
    return {k: agg_n[k] / agg_d[k] for k in agg_d}


def base_value(rule: str | None, prev: float) -> float | None:
    if rule is None:
        return None
    return {"half": 0.5, "zero": 0.0, "prev": prev,
            "inv_prev": 1.0 - prev, "majority": max(prev, 1.0 - prev)}[rule]


def read_pred(split: str, setname: str, search: str, model: str) -> pd.DataFrame:
    f = PRED / split / setname / f"{search}__{model}.csv"
    return pd.read_csv(f, encoding="utf-8-sig")[["y", "p"]]


def curves(split: str, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                            np.ndarray, np.ndarray, np.ndarray]:
    """返回 (ROC 均值, ROC 下界, ROC 上界, PR 均值, PR 下界, PR 上界)。"""
    sets = sorted(p.name for p in (PRED / split).glob("set_*"))
    searches = [s for s in SEARCHES
                if (PRED / split / sets[0] / f"{s}__{model}.csv").is_file()]
    roc_s, pr_s = [], []
    for s in searches:
        r_i, p_i = [], []
        for st in sets:
            d = read_pred(split, st, s, model)
            y, p = d.y.to_numpy(int), d.p.to_numpy(float)
            fpr, tpr, _ = roc_curve(y, p)
            r_i.append(np.interp(GRID, fpr, tpr))
            pr, rc, _ = precision_recall_curve(y, p)
            # sklearn 在末尾追加 (recall=0, precision=1)；留着会让下面的前缀最大值恒为 1
            pr, rc = pr[:-1], rc[:-1]
            # recall 递减排列：沿该方向取前缀最大，即"recall 不低于 r 处的最大精确率"
            env = np.maximum.accumulate(pr)
            p_i.append(np.interp(GRID, rc[::-1], env[::-1]))
        roc_s.append(np.mean(r_i, axis=0))
        pr_s.append(np.mean(p_i, axis=0))
    roc_s, pr_s = np.vstack(roc_s), np.vstack(pr_s)
    return (roc_s.mean(0), roc_s.min(0), roc_s.max(0),
            pr_s.mean(0), pr_s.min(0), pr_s.max(0))


def panel_curve(ax, mean, lo, hi, color, ls, baseline: float | None,
                xlabel: str, ylabel: str, show_y: bool, ylim,
                yticks: list[float] | None = None) -> None:
    ax.plot([0, 1], [0, 1] if baseline is None else [baseline, baseline],
            color="0.55", lw=0.65, ls=(0, (3.2, 2.2)), zorder=1,
            solid_capstyle="butt")
    ax.fill_between(GRID, lo, hi, color=color, alpha=0.17, lw=0, zorder=2)
    ax.plot(GRID, mean, color=color, lw=1.25, ls=ls, zorder=3,
            solid_capstyle="round")
    ax.set_xlim(0, 1)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.5, 1])
    if yticks:
        ax.set_yticks(yticks)
    else:
        # 非取整刻度（0.60/0.75/0.90）读起来像有含义，按 0.2 的整数倍取
        ax.set_yticks(np.arange(np.ceil(ylim[0] * 5) / 5, 1.001, 0.2))
    ax.set_xlabel(xlabel, labelpad=1.5)
    if show_y:
        ax.set_ylabel(ylabel, labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="both", pad=2, length=2.4)
    ax.grid(color="0.94", lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main() -> int:
    d = load_grid(WS)
    prev = prevalence()

    nrow = 2 + len(FLAT_ROWS)
    fig = plt.figure(figsize=(7.2, 10.3))
    gs = fig.add_gridspec(nrow, 3,
                          height_ratios=[2.02, 2.02] + [0.60] * len(FLAT_ROWS),
                          left=0.128, right=0.990, top=0.905, bottom=0.098,
                          wspace=0.155, hspace=0.55)
    axes = np.empty((nrow, 3), dtype=object)
    for i in range(nrow):
        for j in range(3):
            axes[i, j] = fig.add_subplot(gs[i, j])

    # 曲线按（划分, 模型）算一次，ROC 与 PR 共用；PR 的纵轴按全部任务的数据缩放，
    # 否则曲线全挤在 1.0 附近、下半张图是空的（曲线起点即该任务的正例率）。
    C = {sp: {m: curves(sp, m) for m, _ in MODELS} for sp, _, _ in SPLITS}
    pr_lo = min(float(np.min(C[sp][m][4])) for sp, _, _ in SPLITS for m, _ in MODELS)
    pr_hi = float(np.max([np.max(C[sp][m][5]) for sp, _, _ in SPLITS for m, _ in MODELS]))
    # 窗口下沿要留出正例率的位置，否则 PR 的随机水平线被裁掉
    pr_win = (max(0.0, min(pr_lo, min(prev.values())) - 0.08),
              min(1.02, pr_hi + 0.03))

    for j, (sp, _, _) in enumerate(SPLITS):
        for i, (kind, ylab, xlab, win) in enumerate(
                [("roc", "Recall", "1 − specificity", (0.0, 1.02)),
                 ("pr", "Precision", "Recall", pr_win)]):
            for m, _ in MODELS:
                mean, lo, hi = C[sp][m][:3] if kind == "roc" else C[sp][m][3:]
                panel_curve(axes[i, j], mean, lo, hi, MODEL_COLOR[m],
                            MODEL_LS[m], prev[sp] if kind == "pr" else None,
                            xlab, ylab, j == 0, win,
                            [0, 0.5, 1] if kind == "roc" else None)

    for i, (col, _, rule) in enumerate(FLAT_ROWS):
        for j, (sp, _, _) in enumerate(SPLITS):
            panel_flat(axes[2 + i, j], d[d.split == sp], col, None,
                       base_value(rule, prev[sp]), j == 0)

    layout(fig, axes,
           titles=[f"{name}\n({nset})" for _, name, nset in SPLITS],
           row_labels=["ROC", "PR"] + [lab for _, lab, _ in FLAT_ROWS],
           letters=False)
    feature_legend(fig, 0.59, 0.0006)
    h = [Line2D([], [], color=MODEL_COLOR[m], lw=1.3, ls=MODEL_LS[m], label=lab)
         for m, lab in MODELS]
    leg = fig.legend(handles=h, loc="lower center", ncol=4, frameon=False,
                     bbox_to_anchor=(0.59, 0.0345), handletextpad=0.6,
                     columnspacing=1.8, title="Model (curves at 16 features)")
    leg.get_title().set_fontsize(7.8)
    leg.get_title().set_color("0.25")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_clf_grid.{ext}", bbox_inches="tight")
    print(f"[out] {OUT}/fig_clf_grid.png / .pdf")
    print("  正例率:", {k: round(v, 3) for k, v in prev.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
