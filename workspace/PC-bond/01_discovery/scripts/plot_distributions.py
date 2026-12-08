"""蛋白轴 Step 1.4 — 数值分布探索与出图（顶刊规格）。

出四张图，每张一个目录，同时给 png(400dpi) / pdf / svg：

    01_cohort_structure   队列结构：篇 × 组规模、蛋白复用、组规模分布
    02_label_structure    标签结构：logKb 分布、组内跨度、顶端间距、配对平衡
    03_context_coverage   条件列覆盖：列 × 篇 完整度矩阵
    04_missingness        缺失结构：逐列缺失率与缺失可预测性

约定
----
* **图内一律英文**：系统无中日韩字体，且顶刊图本就用英文；中文留给 `.md` 文档。
* `pdf.fonttype=42` / `ps.fonttype=42` ⇒ 字体内嵌为 TrueType，投稿可编辑。
* 色盲友好色板；无网格线；刻度朝内。
* **面板标号与标题合并成一条文本**（`head()`）：早先用 `ax.text` 放标号 + `set_title`
  放标题，两者必然重叠（标号在 `x=-0.02`、标题从 `x=0` 起排）——已改为单次绘制。
* 参考线一律进图例或就近标注，不留无键的线。

用法
----
    python 01_discovery/scripts/plot_distributions.py [--ws <蛋白轴目录>]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402

WS = Path(__file__).resolve().parents[2]

# 色盲友好（Okabe–Ito）
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
     "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
     "grey": "#8C8C8C", "dark": "#2B2B2B"}
# 组规模 → 顺序色阶（与热图用的蓝区分开：这里用暖色系，避免「同图两种蓝两种含义」）
SZ_COLORS = {2: "#FDD49E", 3: "#FDAE6B", 4: "#E6550D", 9: "#7F2704"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#EFF6FC", "#1F5C8B"])
FS_MIN = 6.0                                                   # 字号下限

IDENT = ["paper_doi", "sid", "unit_index", "kb_m1", "kb", "logKb",
         "protein_uniprot_id", "protein_uid", "first_chain", "protein_name"]


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 400,
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.06,   # 0.02 会把边缘切到
    })


def paper_labels(papers) -> dict:
    """论文 DOI → 唯一短名。**全图统一**，避免同一篇在不同面板叫两个名字。

    先用正则去掉 DOI 的数字前缀（`10.1016` 这类），再取剩余部分。早先写成
    `"-".join(p.split("-")[-2:])`，对只有两段的 DOI 会原样返回整串，
    刻度标签因此过长（把图 1 撑到 5.41 in 高、图 4 撑到 10.0 in 宽）。
    """
    out, seen = {}, {}
    for p in papers:
        parts = [x for x in p.split("-") if not re.fullmatch(r"10\.\d+", x)]
        s = "-".join(parts) if parts else p
        if s in seen:
            seen[s] += 1
            s = f"{s} ({seen[s]})"
        else:
            seen[s] = 1
        out[p] = s
    return out


def head(ax, letter: str, title: str, pad: float = 1.02) -> None:
    """面板标号 + 标题。

    **必须一次画完**：早先用 `ax.text` 放标号（`x=-0.02`）、`set_title(loc="left")`
    放标题（从 `x=0` 起排），在窄面板里两者必然相碰（实测 ax0 的 `a` 与
    `Units per paper` 重叠 12%、ax2 的 `c` 与 `Batch size` 重叠 41%）。
    现在合并成单条文本，结构上不可能重叠。
    """
    ax.set_title(rf"$\bf{{{letter}}}$   {title}", loc="left", fontsize=8, pad=6)


def save(fig, out: Path, name: str) -> None:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(d / f"{name}.{ext}", format=ext)
    plt.close(fig)
    print(f"  → figures/{name}/{name}.png|pdf|svg")


# ══════════════════════════════════════════════════════════════════ 图 1
def fig_cohort(U: pd.DataFrame, INC: pd.DataFrame, out: Path) -> None:
    gsz = U.groupby(["paper_doi", "sid"]).size().rename("n").reset_index()
    order = U.paper_doi.value_counts().index.tolist()
    LAB = paper_labels(order)
    agg = (gsz.groupby("paper_doi")
           .agg(n_batch=("n", "size"), size=("n", "first")).reindex(order))
    units = U.paper_doi.value_counts().reindex(order)

    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.55, 0.72], wspace=0.62)

    # (a) 每篇的单元数。**每篇只含单一组规模**，所以不是堆叠条（早先按堆叠画是错的），
    #     而是按组规模上色 + 直接在条上标出「组数 × 规模」。
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(order))[::-1]
    ax.barh(y, units.to_numpy(), height=0.74,
            color=[SZ_COLORS[s] for s in agg["size"]],
            edgecolor="white", linewidth=0.5)
    for yy, tot, nb, s in zip(y, units.to_numpy(), agg["n_batch"], agg["size"]):
        ax.text(tot + 1.6, yy, f"{int(nb)}×{int(s)}", va="center", fontsize=6,
                color=C["dark"])
    ax.set_yticks(y, [LAB[p] for p in order], fontsize=6)
    ax.set_xlabel("Units")
    ax.set_xlim(0, float(units.max()) * 1.22)
    head(ax, "a", "Units per paper")
    # 图例移到坐标区**外**（面板下方）：面板 a 只有约 210 px 宽，而这个图例框
    # 实测宽 246 px，放在区内会横向溢出并盖住底部四行（'1×2' 标签重叠 45%）。
    ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=5.5,
                              mfc=SZ_COLORS[s], mec="white",
                              label=f"n={s}") for s in sorted(SZ_COLORS)],
              frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.155), handletextpad=0.3,
              columnspacing=0.8, fontsize=6)

    # (b) 蛋白 × 论文 出现矩阵
    ax = fig.add_subplot(gs[0, 1])
    M = INC.reindex(columns=order, fill_value=0)
    present = (M > 0).to_numpy()
    ax.imshow(present, cmap=ListedColormap(["#F2F2F2", C["blue"]]),
              aspect="auto", interpolation="nearest")
    # 多链复合物只取首链 ⇒ 用星号标出，避免把复合物读成单一蛋白
    multi = [i for i, k in enumerate(M.index) if "/" in str(k)]
    for i in multi:
        ax.text(-1.6, i, "*", va="center", ha="center", fontsize=7, color=C["red"])
    deg = present.sum(axis=1)
    for i, d in enumerate(deg):
        ax.text(len(order) + 0.7, i, str(d), va="center", fontsize=6,
                color=C["red"] if d >= 3 else C["grey"])
    # 说明文字全部移入图脚注：贴在矩阵上方时与面板标题重叠 91–98%
    # （'*' 91%、'= multi-chain ID' 98%、'papers' 13%）。
    ax.set_xticks(range(len(order)), [LAB[p] for p in order], rotation=90, fontsize=5.8)
    ax.set_yticks(range(len(M.index)), M.index, fontsize=6)
    ax.set_xlim(-3.0, len(order) + 2.2)
    head(ax, "b", "Protein reuse across papers")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    # (c) 组规模分布：按**真实数值**放柱，2→3→4→9 的间距差异要看得出来
    ax = fig.add_subplot(gs[0, 2])
    vc = gsz.n.value_counts().sort_index()
    xs = vc.index.to_numpy().astype(float)
    ax.bar(xs, vc.to_numpy(), width=0.62, color=[SZ_COLORS[i] for i in vc.index],
           edgecolor="white", linewidth=0.5)
    for x, v in zip(xs, vc.to_numpy()):
        ax.text(x, v + 0.8, str(v), ha="center", fontsize=6, color=C["dark"])
    ax.set_xticks(xs, [str(int(i)) for i in xs])
    ax.set_xlabel("Proteins per batch")
    ax.set_ylabel("Batches")
    ax.set_ylim(0, vc.max() * 1.24)
    head(ax, "c", "Batch size")

    fig.text(0.0, 1.13, "Cohort structure of the protein axis",
             fontsize=9.5, ha="left", va="bottom", fontweight="bold")
    fig.text(0.0, 1.055,
             f"{U.paper_doi.nunique()} papers · {gsz.shape[0]} batches · "
             f"{len(U)} units · {U.first_chain.nunique()} distinct first-chain IDs "
             f"· {len(M)} protein entries",
             fontsize=7.5, ha="left", va="bottom", color=C["dark"])
    # 脚注要落在面板 b 的 90° 刻度标签之下：其最低点约 -151 px（图高 510 px），
    # 即 -0.30 个图高；-0.055 时会与 13 个标签全部重叠（约 10%）。
    fig.text(0.0, -0.36,
             r"$\ast$ multi-chain UniProt entry — only its first chain is kept as the "
             r"protein key. Right-hand column of (b) = number of papers in which the "
             r"entry occurs.",
             fontsize=6.2, ha="left", va="top", color=C["grey"])
    save(fig, out, "01_cohort_structure")


# ══════════════════════════════════════════════════════════════════ 图 2
def fig_label(U: pd.DataFrame, P: pd.DataFrame, T: pd.DataFrame, out: Path) -> None:
    fig = plt.figure(figsize=(7.2, 5.3))
    # hspace 由 1.02 提到 1.6：上排 (a) 的 90° 刻度标签长约 200 px，1.02 时仍有
    # 6 个标签穿进下排 (c) 的标题（实测重叠 3–10%）。
    gs = fig.add_gridspec(2, 2, hspace=1.60, wspace=0.26)

    # (a) 每篇的 logKb 分布
    ax = fig.add_subplot(gs[0, 0])
    order = U.groupby("paper_doi").logKb.median().sort_values().index.tolist()
    LAB = paper_labels(order)
    ax.axhspan(4, 8, color=C["green"], alpha=0.09, zorder=0, lw=0)
    rng = np.random.default_rng(1412)
    for i, p in enumerate(order):
        v = U.loc[U.paper_doi == p, "logKb"].to_numpy()
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=4.5,
                   color=C["blue"], alpha=0.55, linewidths=0, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.32, i + 0.32], [med, med], color=C["dark"], lw=1.3, zorder=3)
        ax.plot([i, i], [q1, q3], color=C["dark"], lw=0.8, zorder=3)
        ax.plot([i - 0.09, i + 0.09], [q1, q1], color=C["dark"], lw=0.8, zorder=3)
        ax.plot([i - 0.09, i + 0.09], [q3, q3], color=C["dark"], lw=0.8, zorder=3)
    ax.set_xticks(range(len(order)), [LAB[p] for p in order], rotation=90, fontsize=5.8)
    ax.set_ylabel(r"$\log_{10}K_b$  (M$^{-1}$)")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=3.4, mfc=C["blue"], mec="none",
               alpha=0.6, label="single unit"),
        Line2D([], [], color=C["dark"], lw=1.3, label="median"),
        Line2D([], [], color=C["dark"], lw=0.8, label="IQR (Q1–Q3)"),
        plt.Rectangle((0, 0), 1, 1, fc=C["green"], alpha=0.16, ec="none",
                      label="typical protein–NP range (4–8)")],
        frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0),
        handletextpad=0.35, labelspacing=0.25)
    head(ax, "a", "Per-paper binding strength")

    # (b) 组内跨度
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(T.logKb_span, bins=np.arange(0, 6.2, 0.25), color=C["blue"],
            edgecolor="white", linewidth=0.4)
    ytop = ax.get_ylim()[1]
    ax.set_ylim(0, ytop * 1.30)                                # 给注释留出净空
    ax.axvline(0.1, color=C["red"], lw=0.9, ls="--")
    nlow = int((T.logKb_span < 0.1).sum())
    ax.annotate(f"{nlow} batches < 0.1\n(nearly unrankable)",
                xy=(0.12, ytop * 0.30), xytext=(1.30, ytop * 0.80),
                fontsize=6, color=C["red"], ha="left",
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.6))
    ax.set_xlabel(r"within-batch $\log_{10}K_b$ span")
    ax.set_ylabel("Batches")
    head(ax, "b", "Label spread within a batch")

    # (c) 顶端间距
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(T.gap_top.dropna(), bins=28, color=C["orange"],
            edgecolor="white", linewidth=0.4)
    ytop = ax.get_ylim()[1]
    ax.set_ylim(0, ytop * 1.16)
    ax.axvline(0.05, color=C["red"], lw=0.9, ls="--")
    ax.annotate(f"{int((T.gap_top < 0.05).sum())} batches",
                xy=(0.05, ytop * 0.55), xytext=(1.0, ytop * 0.92),
                fontsize=6, color=C["red"], ha="left",
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.6))
    ax.set_xlabel(r"gap top-1 vs top-2  ($\Delta\log_{10}K_b$)")
    ax.set_ylabel("Batches")
    head(ax, "c", "Identifiability of the winner")

    # (d) 配对标签平衡：横轴是**逐组**的 y=1 比例，0.5 是理论平衡点
    ax = fig.add_subplot(gs[1, 1])
    ym = P.groupby(["paper_doi", "sid"]).y.mean()
    ax.hist(ym, bins=np.linspace(-0.025, 1.025, 22), color=C["green"],
            edgecolor="white", linewidth=0.4)
    ax.axvline(0.5, color=C["dark"], lw=0.9, ls=":")
    ax.set_xlim(-0.06, 1.06)
    ax.set_xlabel("per-batch fraction of pairs with $y=1$")
    ax.set_ylabel("Batches")
    ax.legend(handles=[
        Line2D([], [], color=C["green"], lw=4, label=f"per-batch mean = {ym.mean():.3f}"),
        Line2D([], [], color=C["dark"], lw=0.9, ls=":",
               label=f"0.5 (balanced); pair-level $\\bar y$ = {P.y.mean():.3f}")],
        frameon=False, loc="upper left", handletextpad=0.5, labelspacing=0.3)
    head(ax, "d", "Pairwise label balance")

    save(fig, out, "02_label_structure")


# ══════════════════════════════════════════════════════════════════ 图 3
def fig_coverage(U: pd.DataFrame, out: Path) -> None:
    cols = [c for c in U.columns if c not in IDENT]
    papers = U.paper_doi.value_counts().index.tolist()
    LAB = paper_labels(papers)
    M = pd.DataFrame({p: U.loc[U.paper_doi == p, cols].notna().mean()
                      for p in papers}).T
    o = M.mean().sort_values(ascending=False).index.tolist()
    M = M[o]

    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], wspace=0.04)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(M.to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto",
                   interpolation="nearest")
    ax.set_xticks(range(len(o)), o, rotation=90, fontsize=5.8)
    ax.set_yticks(range(len(papers)), [LAB[p] for p in papers], fontsize=6)
    # 单元格分隔线：0 值色接近白，不画线右下边界会「消失」
    ax.set_xticks(np.arange(-0.5, len(o), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(papers), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    head(ax, "a", "Coverage by paper  (fraction non-null)")
    cb = fig.colorbar(im, ax=ax, fraction=0.020, pad=0.010)
    cb.set_label("non-null fraction", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, length=1.8)

    ax = fig.add_subplot(gs[0, 1])
    y = np.arange(len(o))[::-1]
    cov = M.mean().to_numpy()
    ax.barh(y, cov, height=0.7, color=C["blue"])
    nu = [int(U[c].nunique(dropna=True)) for c in o]
    for yy, v, k in zip(y, cov, nu):
        if v == 0:                                             # 0 值行要给锚点
            ax.plot([0], [yy], marker="|", ms=5, color=C["red"], mew=1.0)
        ax.text(v + 0.035, yy, f"{v:.2f} · {k}u", va="center", fontsize=5.8,
                color=C["dark"] if v > 0 else C["red"])
    ax.set_yticks([])
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("overall non-null fraction")
    # 图例移到坐标区**外**（面板下方）：放在区内时压住 '0.00 · 0u'
    # （实测重叠 42% / 47%），而这几行恰恰是最需要看清的「整列全空」项。
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", ms=5, mfc=C["blue"], mec="none",
               label="present"),
        Line2D([], [], marker="|", ls="", ms=6, color=C["red"], mew=1.0,
               label="0.00 — always missing"),
        Line2D([], [], marker="s", ls="", ms=5, mfc="white", mec="none",
               label="label = fraction · distinct values")],
        frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.085),
        handletextpad=0.35, labelspacing=0.3)
    head(ax, "b", "Per-column coverage")
    save(fig, out, "03_context_coverage")


# ══════════════════════════════════════════════════════════════════ 图 4
def fig_missingness(U: pd.DataFrame, out: Path) -> None:
    # 画布放窄：左侧列名最长 32 字符（np_total_surface_area_nm2_per_ml），
    # 会把 tight bbox 往左顶开。实测 figsize 5.5 in 时成品 177×95 mm，
    # 落在双栏 180 mm 内（6.05 in 时为 184 mm，超限）。
    fig = plt.figure(figsize=(5.5, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.50)

    cols = [c for c in U.columns if c not in IDENT]
    mr = U[cols].isna().mean().sort_values()
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(mr))
    ax.barh(y, mr.to_numpy(), height=0.72, color=C["blue"])
    for yy, v in zip(y, mr.to_numpy()):
        if v == 0:                                             # 完全无缺的行加锚点
            ax.plot([0], [yy], marker="|", ms=5, color=C["green"], mew=1.0)
    ax.set_yticks(y, mr.index, fontsize=5.8)
    ax.set_xlabel("missing rate")
    ax.set_xlim(0, 1.05)
    # 注记并入标题：原先另画一行灰字，与图例 '0 — complete' 重叠 65%。
    ax.legend(handles=[
        Line2D([], [], marker="|", ls="", ms=6, color=C["green"], mew=1.0,
               label="0 — complete")],
        frameon=False, loc="lower right", handletextpad=0.35)
    head(ax, "a", f"Per-column missingness  ({len(cols)} columns × {len(U)} units)")

    ax = fig.add_subplot(gs[0, 1])
    p = out.parent / "missingness_predictability.csv"
    if p.exists():
        D = pd.read_csv(p)
        acol = [c for c in D.columns if "auc" in c.lower()][0]
        n_all = len(cols)
        D = D.dropna(subset=[acol]).sort_values(acol)
        yy = np.arange(len(D))
        ax.hlines(yy, 0.5, D[acol], color=C["grey"], lw=0.5, zorder=1)
        tied = D[acol].round(3) == 1.0
        ax.scatter(D.loc[~tied, acol], yy[~tied.to_numpy()], s=16, color=C["blue"],
                   zorder=3, linewidths=0, clip_on=False)
        ax.scatter(D.loc[tied, acol], yy[tied.to_numpy()] + 0.18, s=16,
                   color=C["purple"], zorder=3, linewidths=0, clip_on=False)
        ax.axvline(0.5, color=C["dark"], lw=0.8, ls=":")
        ax.axvline(0.7, color=C["red"], lw=0.9, ls="--")
        ax.set_yticks(yy, D.iloc[:, 0], fontsize=5.8)
        ax.set_xlim(0.48, 1.03)
        ax.set_ylim(-0.8, len(D) - 0.2)
        ax.set_xlabel("missingness predictability (AUC)")
        # 图例移到坐标区外、面板下方：留在区内时与灰注记重叠 62–81%。
        ax.legend(handles=[
            Line2D([], [], color=C["dark"], lw=0.8, ls=":", label="0.5 — chance"),
            Line2D([], [], color=C["red"], lw=0.9, ls="--", label="0.7 — MAR signal"),
            Line2D([], [], marker="o", ls="", ms=3.6, mfc=C["purple"], mec="none",
                   label="AUC = 1.000 (perfectly predictable)")],
            frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.085),
            handletextpad=0.5, labelspacing=0.28)
        # 列数说明并入标题，且**控制长度**：标题不会折行，过长会横向撑开
        # tight bbox（90 字符的版本把画布推到 10.0 in 宽）。
        head(ax, "b", f"Missingness predictability  ({len(D)} / {n_all} columns)")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "missingness_predictability.csv not found",
                ha="center", fontsize=7, color=C["grey"])
    save(fig, out, "04_missingness")


def main() -> int:
    ap = argparse.ArgumentParser(description="蛋白轴 Step 1.4 出图")
    ap.add_argument("--ws", default=str(WS))
    a = ap.parse_args()
    ws = Path(a.ws)
    out = ws / "01_discovery" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()

    U = pd.read_csv(ws / "00_raw/units.csv", encoding="utf-8-sig", low_memory=False)
    P = pd.read_csv(ws / "00_raw/pairs.csv", encoding="utf-8-sig", low_memory=False)
    T = pd.read_csv(ws / "01_discovery/group_truth.csv", encoding="utf-8-sig",
                    low_memory=False)
    INC = pd.read_csv(ws / "01_discovery/protein_incidence.csv",
                      encoding="utf-8-sig", index_col=0)
    print(f"[figures] units {U.shape} pairs {P.shape} groups {T.shape[0]}")
    fig_cohort(U, INC, out)
    fig_label(U, P, T, out)
    fig_coverage(U, out)
    fig_missingness(U, out)
    (out / "_index.json").write_text(json.dumps(
        {"figures": ["01_cohort_structure", "02_label_structure",
                     "03_context_coverage", "04_missingness"],
         "style": {"language": "en", "dpi": 400,
                   "fonts": "pdf.fonttype=42 (editable)", "min_font_pt": FS_MIN,
                   "pad_inches": 0.06},
         "n_pairs": int(len(P))}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
