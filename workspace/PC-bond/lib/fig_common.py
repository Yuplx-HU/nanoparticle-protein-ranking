"""图 1/图 2 共用的绘图原语。

设计原则：每个视觉通道只承担一件事，且模型之间不共享轨道。

* 纵轴位置 → 模型（每条轨道独立，物理上不重叠）
* 横轴位置 → 指标值本身（读数靠"比位置"，不靠"比斜率"）
* 颜色深浅 → 特征档（单色相有序色阶，灰度打印仍单调）
* 横向细线 → 各套实测值的 min–max
* 上下子轨 → 批规模分层（仅 top-1 / down-1 两行）

为什么不用折线图：若把特征档放在横轴，一格要容纳 4 模型 × 4 档 = 16 条序列共享
坐标，折线必然交叉；而真正的度量值被压到纵轴，只能靠目测斜率判断。行式点图把 16 条
序列拆成 4 条互不干涉的水平轨道。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # noqa: E402
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402

SPLITS = [("batch_cv", "Batch hold-out", "5 splits"),
          ("source_cv", "Source hold-out", "5 splits"),
          ("pair_key_strict", "Protein hold-out", "1 split")]
CONDS = ["c08", "c12", "c16", "c20"]
COND_LAB = ["8", "10–12", "16", "20"]
MODELS = [("rf", "RF"), ("svm", "SVM"),
          ("xgb_noimp", "XGB"), ("tabpfn_noimp", "TabPFN")]
COND_STYLE = [("#C6DBE9", "#8DAFC7"), ("#8FB6D2", "#5C8FAF"),
              ("#4F89B0", "#2F6A93"), ("#1C4E72", "#123D5C")]
GAP = 0.19

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.6, "ytick.labelsize": 8, "legend.fontsize": 7.8,
    "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0,
    "figure.dpi": 300, "savefig.dpi": 300,
})


def agg(g: pd.DataFrame, col: str, wcol: str | None):
    """按批加权求中心，返回 (加权均值, 逐套 min, 逐套 max)。

    排序指标不能直接用"套均值"：各套批数极不均衡（来源泛化 set_1/set_2 各只有
    1 个二元批、set_4 有 37 个），套均值会让"唯一那个批恰好判对"与 37 个批等权。
    判别力指标在测试集行上计算、各套规模相当（66–72 行），用均权即可。
    """
    v = g[col].to_numpy(float)
    w = g[wcol].to_numpy(float) if wcol else np.ones(len(g))
    m = np.isfinite(v) & np.isfinite(w)
    if not m.any() or w[m].sum() <= 0:
        return np.nan, np.nan, np.nan
    return float((v[m] * w[m]).sum() / w[m].sum()), float(v[m].min()), float(v[m].max())


def load_grid(root: Path | None = None) -> pd.DataFrame:
    """读入网格汇总，并把五种策略在同一套划分上合成一行。

    为什么要合成
    ------------
    `06_models/summary.csv` 只有 `bayes` 一种策略，其余四种在
    `06_models/hpo/<策略>/summary.csv`。图 3、图 4 的每个点是「一个模型 ×
    一个特征档」，表 2、表 3 则是 16 个组合逐个列出，两者要对得上，点就必须是
    五种策略在同套划分上的均值。同一套内各策略共用同一批测试批次，因此「先按套
    求策略均值、再按批加权跨套」与「直接按批加权跨全部行」数值相同。

    TabPFN 在五种策略下给出同一组结果，只保留一行再参与平均，否则它的权重会被
    放大五倍。
    """
    root = root or Path(__file__).resolve().parents[1]
    frames = [pd.read_csv(root / "06_models" / "summary.csv",
                          encoding="utf-8-sig")]
    for sub in sorted((root / "06_models/hpo").iterdir()):
        f = sub / "summary.csv"
        if f.is_file():
            frames.append(pd.read_csv(f, encoding="utf-8-sig"))
    d = pd.concat(frames, ignore_index=True)
    keep = d[d.model != "tabpfn_noimp"]
    tp = d[d.model == "tabpfn_noimp"].drop_duplicates(["cond", "split", "set"])
    d = pd.concat([keep, tp], ignore_index=True)
    num = d.select_dtypes("number").columns
    key = ["cond", "split", "set", "model"]
    out = d.groupby(key, as_index=False)[list(num)].mean()
    return out


def axis_window(vals: list[float]) -> tuple[float, float]:
    """横轴窗口 = 全部实测范围 + 8% 留白。

    ★ 不把随机水平纳入范围：AUROC 的 0.5 与 0.85–0.90 的实测值差太远，一旦纳入，
      全部点会被压成一条窄带。随机线是否落在窗内由 `_finish` 判断，落在窗外时
      改用角标注明。
    """
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    lo, hi = float(v.min()), float(v.max())
    pad = max(0.08 * (hi - lo), 0.01)
    return lo - pad, hi + pad


def _row_band(ax, y: float) -> None:
    ax.axhline(y, color="0.962", lw=3.4, zorder=0, solid_capstyle="butt")


def _whisker(ax, x0: float, lo: float, hi: float, y: float, multi: bool,
             light: bool = False) -> None:
    if not multi:
        return
    ax.errorbar([x0], [y], xerr=[[max(x0 - lo, 0.0)], [max(hi - x0, 0.0)]],
                fmt="none", ecolor="0.62" if light else "0.55",
                elinewidth=0.55 if light else 0.65,
                capsize=0 if light else 1.5, capthick=0.6,
                alpha=0.9 if light else 1.0, zorder=2)


def _finish(ax, win, show_models: bool, base: float | None, ylim) -> None:
    lo, hi = win
    if base is None:
        pass            # F1w/F1m 没有固定零假设，不画也不标注
    elif lo <= base <= hi:
        # 基线若贴着轴边，会被读成第二条坐标轴；至少内缩 5% 让它显式站在图内
        span = hi - lo
        if base - lo < 0.09 * span:
            lo = base - 0.09 * span
        if hi - base < 0.09 * span:
            hi = base + 0.09 * span
        ax.set_xlim(lo, hi)
        # 加长虚线：短虚线（3pt 级）与误差线端帽难以区分，5pt 才读得出是"参考线"。
        # 层级压在须线(2)之下，让须线连续穿过，避免白描边把须线切出缺口。
        ax.axvline(base, color="0.28", lw=1.05, ls=(0, (5.2, 2.6)),
                   zorder=2.4, solid_capstyle="butt")
    else:
        # 基线落在窗外则不画：横轴按数据缩放（期刊惯例），该处随机水统一由
        # 图注给出数值。图内不放任何解释性小字。
        pass
    ax.set_xlim(lo, hi)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([mn for _, mn in MODELS][::-1] if show_models else [])
    ax.set_ylim(*ylim)
    # 随机线落在窗外时不画也不加角标：轴按数据缩放是常态（期刊惯例），
    # 随机水平统一在图注里声明，避免角标压到数据。
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.tick_params(axis="x", pad=2)
    ax.grid(axis="x", color="0.94", lw=0.55, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def panel_flat(ax, s: pd.DataFrame, col: str, wcol: str | None,
               base: float | None, show_models: bool) -> None:
    """单层行式点图：4 条模型轨道，每条 4 个特征档点。"""
    multi = s.set.nunique() > 1
    specs, allv = [], []
    for t, (m, _) in enumerate(MODELS):
        y = len(MODELS) - 1 - t
        for k, cond in enumerate(CONDS):
            g = s[(s.cond == cond) & (s.model == m)]
            if not len(g):
                continue
            c_, l_, h_ = agg(g, col, wcol)
            specs.append(dict(y=y, k=k, c=c_, lo=l_, hi=h_))
            allv += [l_, h_]
    win = axis_window(allv)
    ylim = (-0.62, len(MODELS) - 1 + 0.62)   # base=None 时由 _finish 跳过参考线

    for y in {sp["y"] for sp in specs}:
        _row_band(ax, y)
    for sp in specs:
        _whisker(ax, sp["c"], sp["lo"], sp["hi"], sp["y"], multi)
    for sp in specs:
        y, k, c_ = sp["y"], sp["k"], sp["c"]
        ax.plot(c_, y, "o", ms=4.2, mfc=COND_STYLE[k][0], mec=COND_STYLE[k][1],
                mew=0.8, zorder=5)
    _finish(ax, win, show_models, base, ylim)


def panel_tier(ax, s: pd.DataFrame, hi_col: str, hi_w: str,
               lo_col: str, lo_w: str, show_models: bool) -> None:
    """双层行式点图：上子轨=多元批（实心），下子轨=二元批（空心），零点=随机。"""
    multi = s.set.nunique() > 1
    specs, allv = [], []
    for t, (m, _) in enumerate(MODELS):
        yc = len(MODELS) - 1 - t
        for k, cond in enumerate(CONDS):
            g = s[(s.cond == cond) & (s.model == m)]
            if not len(g):
                continue
            a1, a2 = agg(g, hi_col, hi_w), agg(g, lo_col, lo_w)
            specs.append(dict(y=yc, k=k, c1=a1[0], l1=a1[1], h1=a1[2],
                              c2=a2[0], l2=a2[1], h2=a2[2]))
            allv += [a1[1], a1[2], a2[1], a2[2]]
    win = axis_window(allv)
    ylim = (-0.68, len(MODELS) - 1 + 0.68)

    for yc in {sp["y"] for sp in specs}:
        for yy in (yc + GAP, yc - GAP):
            _row_band(ax, yy)
    for sp in specs:
        _whisker(ax, sp["c1"], sp["l1"], sp["h1"], sp["y"] + GAP, multi)
        _whisker(ax, sp["c2"], sp["l2"], sp["h2"], sp["y"] - GAP, multi, light=True)
    for sp in specs:
        yc, k = sp["y"], sp["k"]
        fc, ec = COND_STYLE[k]
        ax.plot(sp["c1"], yc + GAP, "o", ms=3.9, mfc=fc, mec=ec, mew=0.8, zorder=5)
        ax.plot(sp["c2"], yc - GAP, "o", ms=3.6, mfc="white", mec=ec, mew=0.9,
                zorder=5)
    _finish(ax, win, show_models, 0.0, ylim)


def layout(fig, axes, titles: list[str], row_labels: list[str],
           letters: bool = True) -> None:
    """列标题、panel 标号、行标题、难度箭头——共用同一套版式。

    `letters` 为 False 时不写 (a)(b)…：行已有文字标签、列已有标题时，逐格字母
    只是重复定位信息，且超过 26 格就无法用单个字母表示。
    """
    axes = np.asarray(axes, dtype=object)
    nrow, ncol = axes.shape
    for j, name in enumerate(titles):
        axes[0, j].set_title(name, pad=15, linespacing=1.25)
    if letters:
        for i in range(nrow):
            for j in range(ncol):
                axes[i, j].text(-0.155, 1.025, f"({chr(97 + i * ncol + j)})",
                                transform=axes[i, j].transAxes, fontsize=9.2,
                                fontweight="bold", va="bottom", ha="left")
    for i, lab in enumerate(row_labels):
        p = axes[i, 0].get_position()
        fig.text(0.026, (p.y0 + p.y1) / 2, lab, rotation=90, va="center",
                 ha="center", fontsize=8.4, fontweight="bold", linespacing=1.35)


def feature_legend(fig, x: float, y: float, title: str = "Number of selected features"):
    h = [Line2D([], [], marker="o", ls="none", ms=4.6, mfc=fc, mec=ec, mew=0.8,
                label=lab) for (fc, ec), lab in zip(COND_STYLE, COND_LAB)]
    leg = fig.legend(handles=h, loc="lower center", ncol=4, frameon=False,
                     bbox_to_anchor=(x, y), handletextpad=0.35,
                     columnspacing=1.5, title=title)
    leg.get_title().set_fontsize(7.8)
    leg.get_title().set_color("0.25")
    return leg
