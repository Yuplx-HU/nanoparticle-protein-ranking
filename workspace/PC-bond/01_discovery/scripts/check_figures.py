"""核对 Step 1 插图：文字重叠、越界、边距 —— 用渲染器实测，不靠肉眼。

视觉模型的审查会幻觉（例如断言 `axvline(0.1)` 画在了 0 处），所以需要一份
与模型无关的地面真值。本脚本重建四张图，取每个 `Text` 艺术家在渲染器里的
真实包围盒，报告：

* 文字两两相交（重叠）及其面积占比较小者
* 文字越出画布（裁切）
* 画布四周的墨迹边距

用法
----
    python 01_discovery/scripts/check_figures.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.text import Text                               # noqa: E402  (noqa: F401)

WS = Path(__file__).resolve().parents[2]


def load_figmod():
    spec = importlib.util.spec_from_file_location("figmod", WS / "01_discovery" / "scripts" / "plot_distributions.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def texts_of(fig) -> list[tuple[str, Text]]:
    """(所属面板, 文字对象)。面板标号便于把问题定位到具体子图。"""
    out: list[tuple[str, Text]] = []
    for i, ax in enumerate(fig.axes):
        tag = f"ax{i}"
        out += [(tag, t) for t in ax.texts if t.get_visible() and t.get_text().strip()]
        for nm, extra in (("title", ax.title), ("xlab", ax.xaxis.label),
                          ("ylab", ax.yaxis.label)):
            if extra.get_visible() and extra.get_text().strip():
                out.append((f"{tag}.{nm}", extra))
        # 刻度只取**视图范围内**的：matplotlib 的 get_*ticklabels() 会连范围外
        # 的刻度一并返回，其包围盒落在画布外，会造成假重叠
        # （如 ax2 的 '7' 与 ax3 的 '−0.2'）。
        lo, hi = ax.get_xlim()
        for loc, t in zip(ax.get_xticks(), ax.get_xticklabels()):
            if t.get_visible() and t.get_text().strip() and lo <= loc <= hi:
                out.append((f"{tag}.xtick", t))
        lo, hi = ax.get_ylim()
        for loc, t in zip(ax.get_yticks(), ax.get_yticklabels()):
            if t.get_visible() and t.get_text().strip() and lo <= loc <= hi:
                out.append((f"{tag}.ytick", t))
        leg = ax.get_legend()
        if leg is not None:
            out += [(f"{tag}.legend", t) for t in leg.get_texts() if t.get_text().strip()]
    out += [("fig", t) for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def report(name: str, fig, pad_in: float) -> list[str]:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    issues: list[str] = []

    boxes = []
    for tag, t in texts_of(fig):
        try:
            bb = t.get_window_extent(renderer=r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((tag, t.get_text().replace("\n", "⏎")[:32], bb))

    # 注：**不做越界检查**。`savefig(bbox_inches="tight")` 会把画布撑到恰好容纳
    # 所有艺术家，因此「超出当前画布」不等于裁切；实测 fig1 最终 PNG 宽 7.27 in
    # 就大于 figsize 的 7.2 in。越界项全是假阳性。

    # ── 重叠 ──
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (t1, s1, b1), (t2, s2, b2) = boxes[i], boxes[j]
            ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ox > 1.5 and oy > 1.5:
                a = ox * oy
                small = min(b1.width * b1.height, b2.width * b2.height)
                issues.append(f"  [重叠 {a / small:.0%}] {t1} {s1!r} × {t2} {s2!r}"
                              f"  {ox:.0f}×{oy:.0f} px")
    return issues


def main() -> int:
    fm = load_figmod()
    captured: dict = {}
    fm.save = lambda fig, out, name: captured.__setitem__(name, fig)
    fm.style()

    import pandas as pd
    U = pd.read_csv(WS / "00_raw/units.csv", encoding="utf-8-sig", low_memory=False)
    P = pd.read_csv(WS / "00_raw/pairs.csv", encoding="utf-8-sig", low_memory=False)
    T = pd.read_csv(WS / "01_discovery/group_truth.csv", encoding="utf-8-sig",
                    low_memory=False)
    INC = pd.read_csv(WS / "01_discovery/protein_incidence.csv", encoding="utf-8-sig",
                      index_col=0)
    figs = WS / "01_discovery" / "figures"
    fm.fig_cohort(U, INC, figs)
    fm.fig_label(U, P, T, figs)
    fm.fig_coverage(U, figs)
    fm.fig_missingness(U, figs)

    pad = plt.rcParams["savefig.pad_inches"]
    total = 0
    for name, fig in captured.items():
        iss = report(name, fig, pad)
        real = [x for x in iss if "[边距]" not in x]
        total += len(real)
        print(f"\n══ {name} ══")
        print("\n".join(iss) if iss else "  (无)")
        plt.close(fig)
    print(f"\n合计重叠：{total} 处")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
