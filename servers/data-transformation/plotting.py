"""Publication-style figures for the data-transformation skill."""
import numpy as np
import pandas as pd
from utils.plot import plt, save_figures, CB_PALETTE, apply_publication_style


def plot_outlier_box(frame, columns, out_dir, name, formats=("png",),
                     focus=None):
    apply_publication_style()
    cols = list(columns)[:12]
    if focus is not None and focus in cols:
        cols = [focus] + [c for c in cols if c != focus]
    std = (frame[cols] - frame[cols].mean()) / frame[cols].std(ddof=0).replace(0, 1)
    fig, axes = plt.subplots(2, 1, figsize=(max(9, 0.8 * len(cols)), 7),
                             gridspec_kw={"height_ratios": [2, 1]})
    std.boxplot(ax=axes[0], showfliers=True, patch_artist=True,
                boxprops=dict(facecolor="#DCE9F7"), flierprops=dict(
                    marker="o", markersize=3, markerfacecolor="#D55E00",
                    markeredgecolor="none", alpha=0.6))
    axes[0].set_title("Outlier detection — standardized boxplots (IQR rule)")
    axes[0].set_ylabel("Z-score")
    axes[0].tick_params(axis="x", rotation=45)
    target = focus if focus in cols else cols[0]
    s = frame[target].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    axes[1].boxplot(s, vert=False, patch_artist=True,
                    boxprops=dict(facecolor="#DCE9F7"), showfliers=True)
    for v, c in [(q1 - 1.5 * iqr, "#D55E00"), (q3 + 1.5 * iqr, "#D55E00")]:
        axes[1].axvline(v, color=c, linestyle="--", linewidth=1,
                        label="1.5×IQR fence" if v < q1 else None)
    axes[1].set_title(f"{target}: raw scale with 1.5×IQR fences")
    axes[1].set_xlabel(target)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    paths = save_figures(fig, out_dir, name, formats)
    plt.close(fig)
    return paths


def plot_standardize_compare(frame, column, out_dir, name, formats=("png",)):
    apply_publication_style()
    cols = [column] + [c for c in frame.columns if c.startswith(column + "_")]
    colors = [CB_PALETTE[0], CB_PALETTE[1], CB_PALETTE[2]]
    fig, axes = plt.subplots(len(cols), 1, figsize=(8, 2.6 * len(cols)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, c, color in zip(axes, cols, colors):
        ax.hist(frame[c].dropna(), bins=40, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(c)
        ax.set_ylabel("Count")
    axes[-1].set_xlabel("Value")
    fig.suptitle(f"Standardization of {column}: raw vs transformed", fontweight="bold")
    fig.tight_layout()
    paths = save_figures(fig, out_dir, name, formats)
    plt.close(fig)
    return paths


def plot_bin_counts(counts, column, out_dir, name, formats=("png",)):
    apply_publication_style()
    df = pd.DataFrame(counts)
    labels = [f"{b}\n[{lo}, {hi}]" for b, lo, hi in
              zip(df["bin"], df["lower"], df["upper"])]
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(df)), 4.5))
    bars = ax.bar(labels, df["count"], color=CB_PALETTE[1], edgecolor="white")
    for b, v, p in zip(bars, df["count"], df["pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({p}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_title(f"Binning of {column} — sample count per interval")
    ax.set_xlabel("Interval")
    ax.set_ylabel("Samples")
    ax.set_ylim(0, df["count"].max() * 1.18)
    fig.tight_layout()
    paths = save_figures(fig, out_dir, name, formats)
    plt.close(fig)
    return paths


_plot = {
    "outlier_box": plot_outlier_box,
    "standardize_compare": plot_standardize_compare,
    "bin_counts": plot_bin_counts,
}
