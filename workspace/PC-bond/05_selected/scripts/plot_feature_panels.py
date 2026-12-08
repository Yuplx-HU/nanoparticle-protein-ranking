"""特征工程章节配图：六个子图，可单独输出，也可合成一张大图。

设计原则
--------
* 每个子图回答正文里的**一个具体问题**，不重复正文表格已经给出的逐项数值。
* 图内一律英文（期刊惯例，且系统无中日韩字体）。
* Okabe–Ito 色板；无网格线；刻度朝内；字号下限 6 pt；`pdf.fonttype=42`。
* 数据全部来自 `fig_features_data.py` 产出的 `data.json`，本脚本不读原始 CSV。

每个面板拆成 `draw_x(ax, ...)` 与 `panel_x(d, ...)`：前者把内容画到给定坐标轴上，
后者自建画布。合成大图时只需复用 `draw_x`，不需要搬运图元。

六个子图（均取 c16 主档，即正文与结果章用的 16 个特征）
--------
    a  Feature reduction path      从比较对表的 47 列到 16 个特征的完整路径，每步标注操作与增减量
    b  Missingness and the 60% cut 17 个有缺失的列，标出门槛与被 50% 门槛误杀的临界带
    c  Agreement between screeners 四个筛选器两两的 Spearman 秩相关，说明共识规则的必要性
    d  Rank span of the 16 features 16 个入选特征在四个筛选器下的名次跨度
    e  Voting map                  144 个参评候选的票数与平均名次，两条门槛线还原共识规则
    f  Composition of the subset   16 个特征的物理归类、票数与首次进入的档位

用法
----
    python plot_feature_panels.py
    python plot_feature_panels.py --panels d e
    python plot_feature_panels.py --composite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                          # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Rectangle    # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "05_selected" / "figures"
DATA = FIG_DIR / "data.json"

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERM, PURPLE, SKY = "#D55E00", "#CC79A7", "#56B4E9"
GREY, LGREY = "#7A7A7A", "#D9D9D9"

SCREENER = ["Lasso", "SVM-RFE", "Random forest", "XGBoost"]
SCREENER_SHORT = ["Lasso", "SVM-RFE", "RF", "XGBoost"]
SCREENER_COLOR = {"Lasso": BLUE, "SVM-RFE": VERM,
                  "Random forest": GREEN, "XGBoost": PURPLE}

# 图内短名。原始名最长 33 字符，栏宽内放不下。
SHORT = {
    "d_percent_P": "d_P%",
    "d_percent_A": "d_A%",
    "d_percent_S": "d_S%",
    "d_percent_T": "d_T%",
    "d_instability_index": "d_instability",
    "d_kd_hydrophobicity_std": "d_K-D hydro",
    "d_molar_extinction_oxidized": "d_extinct(ox)",
    "d_molar_extinction_reduced": "d_extinct(red)",
    "d_sequence_length": "d_seq_length",
    "size_dls_lat_nm": "DLS size",
    "size_dls_lat_nm_log": "log DLS size",
    "protein_conc_mol_l_b_log10": "log[P]_B",
    "helix_ratio_x_zeta_np_mv": "helix \u00d7 zeta",
    "hydrophobic_pct_x_coating_logp": "hydrophob \u00d7 logP",
    "molecular_weight_x_size_tem_lat_nm": "MW \u00d7 TEM",
    "net_charge_x_coating_tpsa": "charge \u00d7 TPSA",
}

SHORT_FAMILY = {
    "Protein physicochemistry": "Protein properties",
    "Protein\u2013nanoparticle interaction": "Interaction terms",
    "Hydrodynamic size": "Hydrodynamic size",
    "Protein concentration": "Protein conc.",
}

# 首次进入的档位：单色系由深到浅，深 = 门槛更严时即已入选，更稳
TIER_COLOR = {"c08": "#08306B", "c12": "#4292C6", "c16": "#C6DBEF", "c20": "#EFEFEF"}
TIER_LABEL = {"c08": "8", "c12": "12", "c16": "16", "c20": "20"}
TIER_TEXT = {"c08": "white", "c12": "white", "c16": "#222222", "c20": "#222222"}
TIER_ORDER = ["c08", "c12", "c16", "c20"]
TIER_EDGE = {"c08": "white", "c12": "white", "c16": "#8FB4CC", "c20": "#C8C8C8"}

SHORT_STAGE = {
    "Raw columns": "Raw columns",
    "Non-identifier fields": "Non-ID fields",
    "Pair-level columns": "Pair-level",
    "Biological features": "Biological",
    "After missingness filter": "Missingness",
    "After constant filter": "Constant",
    "Candidate pool": "Constructed",
    "Ranked by screeners": "Ranked",
    "Selected subset": "Selected",
}


def setup(font_scale: float = 1.0) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7 * font_scale,
        "axes.labelsize": 7.2 * font_scale,
        "xtick.labelsize": 6.4 * font_scale,
        "ytick.labelsize": 6.4 * font_scale,
        "legend.fontsize": 6.0 * font_scale,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def label(ax, letter: str) -> None:
    ax.text(-0.26, 1.16, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="top", ha="right")


# ── a 数据缩减路径（瀑布图）──────────────────────────────────────────────
# 瀑布图把「每一步改了多少」画成柱子长度，绝对值放在右侧数值列。
# 原来画成等起点的条形图，116→114→105 这类小步子完全看不出来。
STEP_LABEL = {
    "Pair table": "Pair table",
    "Pair-level matrix": "Add descriptors",
    "Biological features": "Drop identifiers",
    "After missingness filter": "Drop >60% missing",
    "After constant filter": "Drop single-valued",
    "Candidate pool": "Construct features",
    "Ranked by screeners": "Drop 8 unranked",
    "Selected subset": "Consensus vote",
}


def draw_a(ax, d: dict, fs: float = 1.0) -> None:
    stages = d["funnel"]
    n = [s["n"] for s in stages]
    y = np.arange(len(n))[::-1]
    x_val = 172            # 右侧数值列的位置

    for i, (yy, curr) in enumerate(zip(y, n)):
        prev = n[i - 1] if i > 0 else 0
        if i == 0:
            ax.barh(yy, curr, height=0.52, color=LGREY,
                    edgecolor="white", lw=0.4, zorder=2)
        else:
            # 上一级的水平面（很淡的横条），让瀑布的台阶看得出来
            ax.barh(yy, prev, height=0.20, color="#F1F1F1",
                    edgecolor="none", zorder=0)
            gain = curr > prev
            lo, hi = min(prev, curr), max(prev, curr)
            ax.barh(yy, hi - lo, left=lo, height=0.52,
                    color=SKY if gain else ORANGE,
                    edgecolor="white", lw=0.4, zorder=2)
            # 竖向虚线：把这一级的新水平接到下一行，形成台阶
            if i < len(n) - 1:
                ax.plot([curr, curr], [yy - 0.26, yy - 0.74], color=GREY, lw=0.5,
                        ls=(0, (1.4, 1.4)), zorder=1)
            # 增减量：段够宽就写进柱子（白字），太窄就贴在外侧
            txt = f"{curr - prev:+d}".replace("-", "\u2212")
            if hi - lo >= 28:
                ax.text((lo + hi) / 2, yy, txt, va="center", ha="center",
                        fontsize=5.9 * fs, color="white", fontweight="bold",
                        zorder=4)
            else:
                ax.text(curr + (2.5 if gain else -2.5), yy, txt, va="center",
                        ha="left" if gain else "right", fontsize=5.8 * fs,
                        color=SKY if gain else ORANGE, fontweight="bold",
                        zorder=4)

        # 结果值：统一放右侧数值列，避免和柱子端点的增减量挤在一起
        ax.text(x_val, yy, f"{curr}", va="center", ha="right",
                fontsize=7.6 * fs, fontweight="bold",
                color=VERM if i == len(n) - 1 else "#222222")

    ax.set_yticks(y)
    ax.set_yticklabels([STEP_LABEL[s["stage"]] for s in stages],
                       fontsize=6.6 * fs)
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.65, len(n) - 0.35)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("Number of columns or features", fontsize=6.6 * fs)
    ax.set_title("From the pair table to 16 features", loc="left",
                 fontweight="bold", pad=7)
    ax.tick_params(axis="y", length=0)


def panel_a(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(3.55, 2.95))
    draw_a(ax, d, fs)
    label(ax, "a")
    return fig


# ── b 缺失率与 60% 门槛 ─────────────────────────────────────────────────
def draw_b(ax, d: dict, fs: float = 1.0) -> None:
    all_rows = sorted([m for m in d["missing"] if m["rate"] > 0],
                      key=lambda r: r["rate"])
    # 只画缺失率 > 40% 的列：它们覆盖了门槛决策的全部关键点。其余 8 列
    # 落在 12%–21%，在单栏高度里放不下，改为图内一行小字交代。
    rows = [r for r in all_rows if r["rate"] > 0.40]
    n_hidden = len(all_rows) - len(rows)
    cut = d["meta"]["missing_cut"] * 100          # 统一用百分数作 x 单位

    ax.axvspan(50, cut, color=ORANGE, alpha=0.11, lw=0, zorder=0)
    ax.axvline(cut, color=VERM, lw=1.0, ls=(0, (4, 2)), zorder=3)
    ax.axvline(50, color=GREY, lw=0.8, ls=(0, (1.6, 1.6)), zorder=3)

    for i, r in enumerate(rows):
        if r["dropped"]:
            c = LGREY
        elif r["selected"]:
            c = VERM
        elif r["constant"]:
            c = GREY
        else:
            c = BLUE
        pct = r["rate"] * 100
        ax.barh(i, pct, height=0.62, color=c, edgecolor="white",
                linewidth=0.4, zorder=2)
        ax.text(pct + 1.8, i, f"{pct:.1f}", va="center",
                fontsize=5.9 * fs, color="#333333")

    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r["col"] for r in rows], fontsize=6.0 * fs)
    ax.set_xlim(0, 116)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Missing rate on the outer training set (%)"
                  + (f"\n{n_hidden} more columns at 12\u201321% missing"
                     if n_hidden else ""), fontsize=6.6 * fs)
    ax.set_title("Missingness and the 60% cut", loc="left",
                 fontweight="bold", pad=7)
    ax.tick_params(axis="y", length=0)

    ax.text(cut - 2.5, len(rows) - 0.72, f"{cut:.0f}%", color=VERM,
            fontsize=6.0 * fs, va="center", ha="right")
    # 阴影带里恰好有 6 列落在 50–60%，其中 2 列最终入选 —— 门槛选择的全部理由。
    band = [r for r in rows if 0.50 < r["rate"] <= cut / 100]
    n_sel = sum(1 for r in band if r["selected"])
    y_band = np.mean([i for i, r in enumerate(rows) if r in band])
    ax.annotate(f"{len(band)} columns in 50\u201360%\n{n_sel} of them selected",
                xy=(56.5, y_band), xytext=(80, y_band - 2.4),
                fontsize=5.7 * fs, color=ORANGE, va="center",
                linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6,
                                shrinkA=0, shrinkB=1))

    handles = [Rectangle((0, 0), 1, 1, fc=VERM, ec="none"),
               Rectangle((0, 0), 1, 1, fc=BLUE, ec="none"),
               Rectangle((0, 0), 1, 1, fc=GREY, ec="none"),
               Rectangle((0, 0), 1, 1, fc=LGREY, ec="none")]
    ax.legend(handles, ["Selected", "Retained",
                        "Dropped, constant", "Dropped, missing"],
              loc="upper center", bbox_to_anchor=(0.5, -0.255), ncol=2,
              frameon=False, handlelength=0.9, handleheight=0.65,
              columnspacing=1.0, borderaxespad=0.0, fontsize=5.6 * fs,
              labelspacing=0.28)


def panel_b(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    draw_b(ax, d, fs)
    label(ax, "b")
    return fig


# ── c 四筛选器的秩相关 ──────────────────────────────────────────────────
def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    for k in np.where(cnt > 1)[0]:
        m = inv == k
        ranks[m] = ranks[m].mean()
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rankdata(a), _rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def draw_c(ax, d: dict, fs: float = 1.0) -> None:
    rows = [r for r in d["consensus"] if r["mean_rank"] is not None]
    mat = np.full((4, 4), np.nan)
    for i, ni in enumerate(SCREENER):
        xi = np.array([r["ranks"][ni] for r in rows], dtype=float)
        for j, nj in enumerate(SCREENER):
            xj = np.array([r["ranks"][nj] for r in rows], dtype=float)
            mat[i, j] = _spearman(xi, xj)

    # aspect="auto"：默认的 equal 会把矩阵压成正方形，在宽扁的格子里显得比其他面板小
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(SCREENER_SHORT, rotation=38, ha="right",
                       fontsize=6.1 * fs)
    ax.set_yticklabels(SCREENER_SHORT, fontsize=6.1 * fs)
    for i in range(4):
        for j in range(4):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6.3 * fs,
                    color="white" if v > 0.55 else "#222222")
    ax.set_title("Agreement between screeners", loc="left",
                 fontweight="bold", pad=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_linewidth(0.5)

    cb = ax.figure.colorbar(im, ax=ax, fraction=0.036, pad=0.03,
                            ticks=[0, 0.5, 1.0])
    cb.set_label("Spearman \u03c1", fontsize=6.0 * fs)
    cb.ax.tick_params(labelsize=5.7 * fs, length=2)
    cb.outline.set_linewidth(0.4)


def panel_c(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    draw_c(ax, d, fs)
    label(ax, "c")
    return fig


# ── d 16 个特征的名次跨度 ───────────────────────────────────────────────
def draw_d(ax, d: dict, fs: float = 1.0) -> None:
    sel = sorted([r for r in d["consensus"] if r["selected"]],
                 key=lambda r: r["mean_rank"])
    y = np.arange(len(sel))[::-1]
    for yy, r in zip(y, sel):
        v = [r["ranks"][k] for k in SCREENER]
        ax.plot([min(v), max(v)], [yy, yy], color=LGREY, lw=1.5,
                solid_capstyle="round", zorder=1)
        for k in SCREENER:
            ax.plot(r["ranks"][k], yy, "o", ms=2.9,
                    color=SCREENER_COLOR[k], mec="white", mew=0.4, zorder=2)
        ax.plot(r["mean_rank"], yy, "|", ms=6.5, color="#222222",
                mew=0.9, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[r["feature"]] for r in sel], fontsize=6.2 * fs)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 280)
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.set_xticklabels(["1", "3", "10", "30", "100"])
    ax.set_ylim(-0.7, len(sel) - 0.3)
    ax.set_xlabel("Rank within each screener (log scale)")
    ax.set_title("Rank span of the 16 selected features", loc="left",
                 fontweight="bold", pad=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)

    handles = [Line2D([], [], marker="o", ls="", ms=2.9,
                      color=SCREENER_COLOR[k], label=k) for k in SCREENER]
    handles.append(Line2D([], [], marker="|", ls="", ms=6,
                          color="#222222", label="Mean"))
    # 图例放到坐标区外侧：内侧右上角正好压着 PVAL/mean rank 最大的那几个点
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.015, 1.0),
              frameon=False, ncol=1, handletextpad=0.35,
              borderaxespad=0.0, fontsize=5.5 * fs, labelspacing=0.22)


def panel_d(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(4.4, 3.7))
    draw_d(ax, d, fs)
    label(ax, "d")
    return fig


# ── e 票数与名次（决定是否入选的那张图）──────────────────────────────────
def draw_e(ax, d: dict, fs: float = 1.0) -> None:
    rows = d["consensus"]
    prm = d["tiers"][d["meta"]["main_tier"]]["params"]
    v_cut, r_cut = prm["votes"], prm["mean_rank_max"]
    rng = np.random.default_rng(7)
    cnt = {v: sum(1 for r in rows if r["votes"] == v) for v in range(1, 5)}
    n_hit = sum(1 for r in rows if r["votes"] >= v_cut or r["mean_rank"] <= r_cut)
    n_sel = sum(1 for r in rows if r["selected"])

    # 票数门槛右侧整片都满足第一分支 —— 先把这片区域涂出来
    ax.axvspan(v_cut - 0.5, 4.5, color=VERM, alpha=0.055, lw=0, zorder=0)
    ax.axvline(v_cut - 0.5, color=VERM, lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax.axhline(r_cut, color=GREY, lw=0.8, ls=(0, (2, 2)), zorder=1)

    for r in rows:
        jitter = rng.uniform(-0.23, 0.23)
        if r["selected"]:
            ax.scatter(r["votes"] + jitter, r["mean_rank"], s=17, c=VERM,
                       edgecolors="white", linewidths=0.35, alpha=0.95, zorder=4)
        elif r["votes"] >= v_cut:
            # 过了票数门槛、但被 16 个的上限截掉
            ax.scatter(r["votes"] + jitter, r["mean_rank"], s=11,
                       facecolors="none", edgecolors=ORANGE, linewidths=0.6,
                       alpha=0.9, zorder=3)
        else:
            ax.scatter(r["votes"] + jitter, r["mean_rank"], s=5.5, c=GREY,
                       alpha=0.30, edgecolors="none", zorder=2)

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([f"{v}\n(n = {cnt[v]})" for v in range(1, 5)],
                       fontsize=6.2 * fs)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(106, -6)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Screeners placing the feature in their top 25",
                  fontsize=6.8 * fs)
    ax.set_ylabel("Mean rank (lower is better)", fontsize=6.8 * fs)
    ax.set_title("Votes and mean rank decide selection", loc="left",
                 fontweight="bold", pad=7)

    ax.text(v_cut - 0.42, -4.2, f"{v_cut} votes", color=VERM,
            fontsize=5.9 * fs, ha="left", va="top")
    ax.text(4.44, r_cut - 1.8, f"rank {r_cut}", color=GREY,
            fontsize=5.9 * fs, ha="right", va="bottom")
    ax.text(4.42, 62, f"{n_sel} of {n_hit}\nkept", color=VERM, ha="right",
            va="center", fontsize=6.0 * fs, fontweight="bold", linespacing=1.3)

    handles = [Line2D([], [], marker="o", ls="", ms=4.2, color=VERM,
                      label=f"Kept (n = {n_sel})"),
               Line2D([], [], marker="o", ls="", ms=4.0, markerfacecolor="none",
                      markeredgecolor=ORANGE, label=f"Hit, cut by the cap (n = {n_hit - n_sel})"),
               Line2D([], [], marker="o", ls="", ms=3.2, color=GREY,
                      alpha=0.55, label=f"One vote (n = {cnt[1]})")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.01),
              frameon=False, handletextpad=0.35, borderaxespad=0.0,
              fontsize=5.5 * fs, labelspacing=0.24)


def panel_e(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(3.55, 2.95))
    draw_e(ax, d, fs)
    label(ax, "e")
    return fig


# ── f 16 个特征的构成（一格 = 一个特征）──────────────────────────────────
ORIGIN_COLOR = {"Carried over": BLUE, "Engineered": ORANGE}


def draw_f(ax, d: dict, fs: float = 1.0) -> None:
    order = d["family_order"]
    sel = [r for r in d["consensus"] if r["selected"]]
    y = np.arange(len(order))[::-1]
    n_max = 0

    for yy, name in zip(y, order):
        members = sorted([r for r in sel if r.get("family") == name],
                         key=lambda r: (TIER_ORDER.index(r["first_tier"]),
                                        r["mean_rank"]))
        n_max = max(n_max, len(members))
        for j, r in enumerate(members):
            # 左侧窄条标来历（沿用 / 构造），主方块的颜色标首次进入的档位
            ax.add_patch(Rectangle((j + 0.05, yy - 0.30), 0.11, 0.60,
                                   facecolor=ORIGIN_COLOR[r["origin"]],
                                   edgecolor="none", zorder=3))
            ax.add_patch(Rectangle((j + 0.16, yy - 0.30), 0.79, 0.60,
                                   facecolor=TIER_COLOR[r["first_tier"]],
                                   edgecolor=TIER_EDGE[r["first_tier"]],
                                   lw=0.7, zorder=2))
            ax.text(j + 0.555, yy, str(r["votes"]), ha="center", va="center",
                    fontsize=5.6 * fs, color=TIER_TEXT[r["first_tier"]], zorder=4)

    ax.text(n_max + 0.55, y[0], "A \u2212 B differences",
            va="center", ha="left", fontsize=5.6 * fs, color=GREY)
    ax.text(n_max + 0.55, y[1], "product terms",
            va="center", ha="left", fontsize=5.6 * fs, color=GREY)

    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_FAMILY.get(o, o) for o in order],
                       fontsize=6.3 * fs)
    ax.set_xlim(-0.05, 12.4)
    ax.set_ylim(-0.55, len(order) - 0.45)
    ax.set_xticks([])
    ax.set_xlabel("One square = one feature; digit = votes in the top 25",
                  fontsize=6.2 * fs)
    ax.set_title("Composition of the 16 features", loc="left",
                 fontweight="bold", pad=7)
    ax.tick_params(axis="y", length=0)
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, fc=TIER_COLOR[t], ec="none",
                         label=f"entered at {TIER_LABEL[t]}")
               for t in TIER_ORDER[:3]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.24),
              frameon=False, ncol=3, handlelength=0.9, handleheight=0.7,
              columnspacing=1.1, borderaxespad=0.0, fontsize=5.7 * fs,
              labelspacing=0.3)


def panel_f(d: dict, fs: float = 1.0):
    setup(fs)
    fig, ax = plt.subplots(figsize=(3.9, 2.35))
    draw_f(ax, d, fs)
    label(ax, "f")
    return fig


PANELS = {"a": panel_a, "b": panel_b, "c": panel_c,
          "d": panel_d, "e": panel_e, "f": panel_f}
DRAW = {"a": draw_a, "b": draw_b, "c": draw_c,
        "d": draw_d, "e": draw_e, "f": draw_f}
SIZES = {"a": (3.55, 2.95), "b": (3.9, 3.2), "c": (3.45, 2.85),
         "d": (4.4, 3.5), "e": (3.55, 2.95), "f": (3.9, 2.35)}


def save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 400} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", **kw)
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf / .svg")


def composite(d: dict, fs: float = 0.90):
    """2 行 3 列的合成版：上排 a b c，下排 d e f。"""
    setup(fs)
    fig = plt.figure(figsize=(7.25, 5.95))
    gs = fig.add_gridspec(2, 3, hspace=0.60, wspace=0.86,
                          left=0.088, right=0.975, top=0.950, bottom=0.070)
    cells = {"a": gs[0, 0], "b": gs[0, 1], "c": gs[0, 2],
             "d": gs[1, 0], "e": gs[1, 1], "f": gs[1, 2]}
    for key, cell in cells.items():
        ax = fig.add_subplot(cell)
        DRAW[key](ax, d, fs)
        ax.text(-0.34, 1.19, key, transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="top", ha="right")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="*", default=None)
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--composite", action="store_true")
    args = ap.parse_args()

    d = load()
    keys = args.panels if args.panels else list(PANELS)
    for k in keys:
        if k not in PANELS:
            raise SystemExit(f"未知面板 {k}")
        save(PANELS[k](d, fs=args.font_scale), f"panel_{k}")

    if args.composite:
        save(composite(d), "fig2_feature_engineering")


if __name__ == "__main__":
    main()
