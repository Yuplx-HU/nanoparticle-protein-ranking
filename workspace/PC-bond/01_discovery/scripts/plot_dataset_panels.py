"""数据集章节配图：六个子图，可单独输出，也可合成一张大图。

设计原则与 `plot_feature_panels.py` 一致：每个子图回答正文里的一个具体问题，
图内英文，Okabe–Ito 色板，无网格线，刻度朝内，`pdf.fonttype=42`。
数据全部来自 `fig_dataset_data.py` 产出的 `data.json`。

六个子图
--------
    a  From 497 to 291 units  瀑布：497 → 484 → 474 → 291
    b  Composition of the data 每个字段的类别占比，占比 <1% 并作 other
    c  Within- vs between-batch 每个批次一点：横轴批内中位数，纵轴批内跨度
    d  Paper contribution      13 篇论文的单元数，前两篇合计用括号标出
    e  Protein coverage        16 种蛋白质的单元数与出现论文数
    f  Numeric features        8 个数值列的分布与记录率，按样本计

用法
----
    python plot_dataset_panels.py
    python plot_dataset_panels.py --panels b
    python plot_dataset_panels.py --composite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402
from matplotlib.ticker import NullLocator             # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "01_discovery" / "figures" / "fig1_dataset"
DATA = FIG_DIR / "data.json"

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERM, PURPLE, SKY = "#D55E00", "#CC79A7", "#56B4E9"
GREY, LGREY, FAINT = "#7A7A7A", "#D9D9D9", "#F0F0F0"

STAGE = {
    "Source units": ("Source units", "32 papers, manual extraction"),
    "Drop Hill > 1.5": ("Hill n > 1.5",
                        "apparent constant off the M$^{-1}$ scale"),
    "Merge repeats": ("Repeated runs", "same batch, same protein"),
    "Drop single-protein batches": ("Single-protein batches", "nothing to compare"),
}

# 字段与类别的简短英文写法，只用于图内文字
SHORT_FIELD = {
    "Core material": "Core material",
    "Shape": "Shape",
    "Coating class": "Coating",
    "Buffer": "Buffer",
}
SHORT_ITEM = {
    "Gold": "gold", "Iron oxide": "iron oxide", "Silver": "silver",
    "Silica": "silica", "Sphere": "sphere", "Rod": "rod",
    "Triangular prism": "prism", "Triangular plates": "plate", "Cubic": "cubic",
    "Small molecule": "small molecule", "Monomeric polymer": "monomeric polymer",
    "Phosphate buffer": "phosphate", "Tris": "Tris", "PBS": "PBS",
    "DPBS": "DPBS", "Water": "water", "Fluorescence quenching": "fluorescence",
    "ITC": "ITC", "Not recorded": "not recorded",
}

# 物种前缀缩写：标签宽度是这一列最紧的约束
def short_species(name: str) -> str:
    return (name.replace("Bovine ", "b. ").replace("Human ", "h. ")
                .replace("Porcine ", "p. "))

PAPER_BINS = [(1, 1, "1 paper", "#9EC9E2"),
              (2, 3, "2 \u2013 3 papers", "#4A94C4"),
              (4, 5, "4 \u2013 5 papers", "#1F6DA8"),
              (6, 99, "\u2265 6 papers", "#10324F")]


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
    ax.text(-0.30, 1.15, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="top", ha="right")


def bin_color(value: float, bins) -> str:
    for lo, hi, _, color in bins:
        if lo <= value <= hi:
            return color
    return bins[-1][3]


# ── a 单元账目（瀑布，样式同特征工程图 a）───────────────────────────
def draw_a(ax, d: dict, fs: float = 1.0) -> None:
    """每一步只画该步的增减量，浅灰横条给出上一步的水平面。

    与特征工程图 2a 同一套画法：柱长为增减，竖向虚线把新水平接到下一行，
    增减量写在柱内（够宽）或柱外，右侧一列写存量。
    """
    steps = d["funnel"]
    n = [s["n"] for s in steps]
    y = np.arange(len(n))[::-1]
    x_val = 604

    for i, (yy, curr) in enumerate(zip(y, n)):
        prev = n[i - 1] if i > 0 else 0
        if i == 0:
            ax.barh(yy, curr, height=0.56, color=LGREY, edgecolor="white",
                    lw=0.4, zorder=2)
        else:
            ax.barh(yy, prev, height=0.22, color=FAINT, edgecolor="none", zorder=0)
            lo, hi = min(prev, curr), max(prev, curr)
            ax.barh(yy, hi - lo, left=lo, height=0.56, color=ORANGE,
                    edgecolor="white", lw=0.4, zorder=2)
            if i < len(n) - 1:
                ax.plot([curr, curr], [yy - 0.25, yy - 0.75], color=GREY, lw=0.5,
                        ls=(0, (1.4, 1.4)), zorder=1)
            txt = f"\u2212{prev - curr}"
            if hi - lo >= 60:
                ax.text((lo + hi) / 2, yy, txt, va="center", ha="center",
                        fontsize=6.0 * fs, color="white", fontweight="bold",
                        zorder=4)
            else:
                ax.text(lo - 3, yy, txt, va="center", ha="right",
                        fontsize=5.8 * fs, color=ORANGE, fontweight="bold",
                        zorder=4)
        ax.text(x_val, yy, f"{curr}", va="center", ha="right",
                fontsize=7.6 * fs, fontweight="bold",
                color=VERM if i == len(n) - 1 else "#222222")

    ax.set_yticks(y)
    ax.set_yticklabels([STAGE[s["stage"]][0] for s in steps],
                       fontsize=6.6 * fs)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 640)
    ax.set_ylim(-0.62, len(n) - 0.18)
    ax.set_xticks([0, 200, 400])
    ax.set_xlabel("Measurement units")


# ── b 各类别占比：一根条一个类别 ────────────────────────────────────
def _item_rows(row: dict) -> tuple[list[list], int]:
    """按占比降序，占比不足 1% 的类别并作 other。"""
    total = row["total"]
    items = sorted(row["items"], key=lambda i: -i["n"])
    big = [[SHORT_ITEM[i["label"]], i["n"]] for i in items if i["n"] / total >= 0.01]
    small = [i["n"] for i in items if i["n"] / total < 0.01]
    if small:
        big.append(["other", sum(small)])
    return big, total


def draw_b(ax, d: dict, fs: float = 1.0) -> None:
    """字段分组，每行一个类别，条长即该类别的占比。

    组名写在组首行的上方空隙里，不额外占一行；组内按占比降序。
    """
    gap = 1.12
    yy = 0.0
    bar_x = 0.0
    labels, positions, bars = [], [], []
    group_marks = []

    for row in d["composition"]:
        group_marks.append((yy + 0.68, SHORT_FIELD[row["field"]]))
        items, total = _item_rows(row)
        for name, v in items:
            labels.append(name)
            positions.append(yy)
            bars.append(v / total * 100)
            yy -= 1.0
        yy -= gap

    ax.barh(positions, bars, height=0.68, color=BLUE, edgecolor="none", zorder=2)
    for yv, v in zip(positions, bars):
        ax.text(v + 1.6, yv, f"{v:.1f}" if v >= 0.05 else "<1",
                fontsize=5.5 * fs, color=BLUE, va="center", ha="left", zorder=3)

    for gy, name in group_marks:
        ax.text(bar_x, gy, name, fontsize=5.7 * fs, color="#1A1A1A",
                va="bottom", ha="left", fontweight="bold")

    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=5.6 * fs)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_xlim(0, 106)
    ax.set_ylim(yy + 0.55, 1.18)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of the 347 pairs (%)")
    ax.spines["left"].set_visible(False)


# ── c 批内跨度与批间差异 ────────────────────────────────────────────
def draw_c(ax, d: dict, fs: float = 1.0) -> None:
    """一个点一个批次：横轴是批内中位数，纵轴是批内跨度。

    点在纵向挤在 0 至 2 之间，横向铺满 2.8 至 13.2。两处刻度反映的是同一批
    数据的两个来源，批间差异比批内差异大一个量级，这一点用眼睛量即可。
    """
    rows = d["batches"]
    xs = [b["med"] for b in rows]
    ys = [b["span"] for b in rows]

    ax.scatter(xs, ys, s=11, facecolor=SKY, edgecolor="#1F6FA8",
               linewidth=0.45, alpha=0.85, zorder=3)

    med = d["meta"]["span_median"]
    ax.axhline(med, color=GREY, lw=0.5, ls=(0, (2.2, 2.2)), zorder=1)
    ax.text(13.9, med + 0.10, f"median span {med:.2f}", fontsize=5.8 * fs,
            color=GREY, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.9, alpha=0.9))

    lo, hi = min(xs), max(xs)
    yb = 5.88
    ax.annotate("", xy=(hi, yb), xytext=(lo, yb),
                arrowprops=dict(arrowstyle="<->", color=VERM, lw=0.7,
                                shrinkA=0, shrinkB=0))
    for xv in (lo, hi):
        ax.plot([xv, xv], [yb - 0.16, yb + 0.10], color=VERM, lw=0.6)
    ax.text(lo - 0.35, yb + 0.26,
            f"batch medians {lo:.1f} \u2013 {hi:.1f}, {hi - lo:.1f} decades",
            fontsize=5.5 * fs, color=VERM, ha="left", va="bottom")

    ax.set_xlim(2.2, 14.0)
    ax.set_ylim(-0.30, 6.45)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xticks([3, 6, 9, 12])
    ax.set_xlabel("Batch median log$_{10}$ $K_b$ (M$^{-1}$)")
    ax.set_ylabel("Within-batch span\n(log$_{10}$ units)")


# ── d 论文贡献 ──────────────────────────────────────────────────────
def draw_d(ax, d: dict, fs: float = 1.0) -> None:
    rows = d["papers"]
    x = np.arange(len(rows))
    units = [r["units"] for r in rows]

    ax.bar(x, units, 0.50, color=BLUE, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["rank"]) for r in rows])
    ax.set_xlabel("Papers, ranked by unit count")
    ax.set_ylabel("Measurement units")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 40, 80])

    # 前两篇合计：括号画在柱顶以上，读数写在括号上方
    yb = 114
    ax.plot([-0.34, -0.34, 1.34, 1.34], [yb - 4, yb, yb, yb - 4],
            color=VERM, lw=0.7, clip_on=False)
    ax.text(-0.34, yb + 1.5, f"top 2 = {rows[1]['cum'] * 100:.1f}%",
            fontsize=5.9 * fs, color=VERM, ha="left", va="bottom")
    ax.text(0, units[0] - 4, f"{units[0]}", fontsize=5.6 * fs, color="white",
            ha="center", va="top")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, [r["cum"] * 100 for r in rows], color=ORANGE, lw=0.9,
             marker="o", ms=1.9, zorder=3)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 50, 100])
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.set_yticks([0, 50, 100])


# ── e 蛋白质覆盖 ────────────────────────────────────────────────────
def draw_e(ax, d: dict, fs: float = 1.0) -> None:
    rows = d["proteins"][::-1]
    y = np.arange(len(rows))
    vals = [r["units"] for r in rows]
    colors = [bin_color(r["n_papers"], PAPER_BINS) for r in rows]

    ax.barh(y, vals, 0.66, color=colors, edgecolor="none")
    for yy, v in zip(y, vals):
        ax.text(v + 1.2, yy, str(v), fontsize=5.6 * fs, va="center", color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels([r["short"] for r in rows])
    ax.tick_params(axis="y", length=0, pad=1.5, labelsize=5.2 * fs)
    ax.set_xlim(0, 68)
    ax.set_xlabel("Measurement units")
    ax.set_ylim(-0.7, len(rows) - 0.3)

    handles = [Patch(color=c, label=lab) for lo, hi, lab, c in PAPER_BINS]
    ax.legend(handles=handles, loc="lower right", frameon=False, handlelength=1.0,
              borderaxespad=0.0, title="Appears in", title_fontsize=5.8 * fs,
              labelspacing=0.35)


DRAW = {"a": draw_a, "b": draw_b, "c": draw_c, "d": draw_d, "e": draw_e}
TITLE = {
    "a": "From 497 to 291 units",
    "b": "Composition of the data",
    "c": "Within- vs between-batch",
    "d": "Paper contribution",
    "e": "Protein coverage",
}
PANEL_SIZE = {"a": (3.05, 2.15), "b": (3.25, 2.55), "c": (3.15, 2.25),
              "d": (3.05, 2.15), "e": (3.05, 2.35)}

# ── f 数值列：轴范围、刻度与是否按对数分段 ──────────────────────────
FEAT = {
    "size_tem_lat_nm": dict(title="TEM size (nm)", log=True, lo=4, hi=220,
                            ticks=[10, 30, 100], labels=["10", "30", "100"]),
    "size_dls_lat_nm": dict(title="DLS size (nm)", log=True, lo=4, hi=260,
                            ticks=[5, 25, 100], labels=["5", "25", "100"]),
    "zeta_np_mv": dict(title="Zeta potential (mV)", log=False, lo=-80, hi=85,
                       ticks=[-60, 0, 60], labels=["\u221260", "0", "60"]),
    "lspr_peak_lat_nm": dict(title="LSPR peak (nm)", log=False, lo=410, hi=535,
                             ticks=[430, 480, 530], labels=["430", "480", "530"]),
    "ph": dict(title="pH", log=False, lo=5.4, hi=7.65,
               ticks=[5.6, 6.5, 7.4], labels=["5.6", "6.5", "7.4"]),
    "temperature": dict(title="Temperature (K)", log=False, lo=288, hi=312,
                        ticks=[293, 298, 303, 310],
                        labels=["293", "298", "303", "310"]),
    "protein_conc_mol_l": dict(title="Protein concentration (M)", log=True,
                               lo=1e-8, hi=3e-3, ticks=[1e-7, 1e-5, 1e-3],
                               labels=["10$^{-7}$", "10$^{-5}$", "10$^{-3}$"]),
    "incubation_time": dict(title="Incubation time (h)", log=True, lo=0.12, hi=0.8,
                            ticks=[0.2, 0.5], labels=["0.2", "0.5"]),
}
FEAT_ORDER = list(FEAT)


def draw_f(axes, d: dict, fs: float = 1.0) -> None:
    """一格一个数值列：直方图，右上角标本列的样本数。

    纵轴为样本数，各格独立定标，故只标横轴刻度，不标纵轴刻度。
    分段按对数等距的列（粒径、浓度、孵育时间）横轴用对数刻度。
    """
    feats = {f["key"]: f for f in d["numeric"]}
    for ax, key in zip(axes, FEAT_ORDER):
        cfg = FEAT[key]
        v = np.asarray(feats[key]["values"], dtype=float)
        edges = (np.logspace(np.log10(cfg["lo"]), np.log10(cfg["hi"]), 13)
                 if cfg["log"] else np.linspace(cfg["lo"], cfg["hi"], 13))
        h, _, _ = ax.hist(v, bins=edges, color=BLUE, edgecolor="white",
                          linewidth=0.35, zorder=2)
        if cfg["log"]:
            ax.set_xscale("log")
        ax.set_xlim(cfg["lo"], cfg["hi"])
        ax.set_ylim(0, max(h.max() * 1.42, 1))
        ax.set_xticks(cfg["ticks"])
        ax.set_xticklabels(cfg["labels"], fontsize=5.4 * fs)
        if cfg["log"]:                      # 对数轴上只留指定刻度，其余小刻度不标数
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([])
        ax.tick_params(axis="x", length=2.2, pad=1.6)
        ax.spines["left"].set_visible(False)
        ax.set_title(cfg["title"], loc="left", fontsize=6.1 * fs, pad=3)
        ax.text(0.985, 0.93, f"n = {feats[key]['n']}", transform=ax.transAxes,
                ha="right", va="top", fontsize=5.4 * fs, color=GREY)


def save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 400} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", **kw)
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf / .svg")


def panel(key: str, d: dict, fs: float = 1.0):
    setup(fs)
    if key == "f":
        fig, axes = plt.subplots(2, 4, figsize=(7.0, 1.95))
        fig.subplots_adjust(left=0.045, right=0.988, top=0.80, bottom=0.16,
                            wspace=0.30, hspace=0.92)
        draw_f(axes.ravel(), d, fs)
        fig.text(0.008, 0.965, "f", fontsize=9.5, fontweight="bold",
                 va="top", ha="left")
        fig.text(0.030, 0.930, "Numeric features", fontsize=8.4,
                 fontweight="bold", va="top", ha="left")
        return fig
    fig, ax = plt.subplots(figsize=PANEL_SIZE[key])
    fig.subplots_adjust(left=0.22, right=0.965, top=0.86, bottom=0.19)
    DRAW[key](ax, d, fs)
    ax.set_title(TITLE[key], loc="left", fontweight="bold", pad=6)
    label(ax, key)
    return fig


def composite(d: dict, fs: float = 0.92):
    """上区左列 a c d、右列 b e，下区通栏 f。

    b 与 e 都是行数很多的横条图，长度编码占比，放在同一列才不会把行距压扁；
    a c d 是账目、散点与柱，横向展开即可，放另一列。f 是八格直方图，
    需要通栏宽度才能让每格的横轴刻度分开。
    """
    setup(fs)
    fig = plt.figure(figsize=(7.2, 9.1))
    gs_l = fig.add_gridspec(3, 1, hspace=0.52, left=0.136, right=0.532,
                            top=0.962, bottom=0.300,
                            height_ratios=[0.80, 0.96, 1.12])
    gs_r = fig.add_gridspec(2, 1, hspace=0.36, left=0.734, right=0.974,
                            top=0.962, bottom=0.300)
    slots = {"a": (gs_l, 0), "c": (gs_l, 1), "d": (gs_l, 2),
             "b": (gs_r, 0), "e": (gs_r, 1)}
    for key, (gs, idx) in slots.items():
        ax = fig.add_subplot(gs[idx, 0])
        DRAW[key](ax, d, fs)
        ax.set_title(TITLE[key], loc="left", fontweight="bold", pad=5,
                     fontsize=8.4 * fs, color="black")
        ax.annotate(key, xy=(0, 1.0), xycoords="axes fraction",
                    xytext=(-21, 1.5), textcoords="offset points",
                    fontsize=10.5, fontweight="bold", va="bottom", ha="right")

    gs_f = fig.add_gridspec(2, 4, hspace=0.95, wspace=0.30, left=0.052,
                            right=0.974, top=0.232, bottom=0.042)
    axes_f = [fig.add_subplot(gs_f[i // 4, i % 4]) for i in range(8)]
    draw_f(axes_f, d, fs)
    fig.text(0.010, 0.262, "f", fontsize=10.5, fontweight="bold",
             va="bottom", ha="left")
    fig.text(0.038, 0.262, "Numeric features", fontsize=8.4, fontweight="bold",
             va="bottom", ha="left")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="*", default=list("abcdef"))
    ap.add_argument("--composite", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    d = load()
    for key in args.panels:
        save(panel(key, d, args.scale), f"panel_{key}")
    if args.composite:
        save(composite(d, 0.92), "fig1_dataset")


if __name__ == "__main__":
    main()
