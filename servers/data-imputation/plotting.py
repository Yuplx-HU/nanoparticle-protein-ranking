"""Imputation comparison visualization — publication-quality plots.

Generates two composite figures comparing the original (pre-imputation)
feature table with one or more imputation strategies.

Two data modes:

1. Explicit paths (recommended when chaining from the data-imputation skill):
   pass `original_path` (original CSV) and `strategy_paths={label: csv}` — no
   directory assembly required.
2. Directory tree: any sub-directory of `<base>/imputed/` that contains a
   `features.csv` is treated as one strategy (original at `<base>/features/
   features.csv`).

The pre-imputation missing-value overview is intentionally NOT produced here:
that view (missing + mixed-type anomaly, colour-coded) now lives in the
`data-exploration` skill, which is the single authority computing both masks.

Well-known strategy labels (`ert`/`iterative`, `knn`, `median`/`statistical`)
receive friendly labels and stable Okabe-Ito colours; unknown names fall back
to the Okabe-Ito cycle. Pass `strategies={dir_name: label}` to override labels
or restrict which directories are compared in tree mode.

Colourblind-friendly (Okabe-Ito), 300 DPI, PNG+PDF+SVG output.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re
import numpy as np
import pandas as pd

from utils.plot import apply_publication_style, save_figures

# ── Strategy presentation ──────────────────────────────────────────────────
# Friendly labels + stable colours for well-known imputation directory names.
_LABELS = {
    "ert": "Iterative (ERT)", "iterative": "Iterative (ERT)",
    "knn": "KNN (k=5)",
    "median": "Median", "statistical": "Median",
    "rf": "Random Forest",
}
# Distinct, high-contrast hues so methods never blend:
#   median -> green, knn -> blue, rf -> orange, ert -> reddish purple.
# (Previously median=#009E73 and knn=#56B4E9 were both blue-green and hard
# to tell apart; knn is now a deeper blue #0072B2.)
_COLORS = {
    "ert": "#CC79A7", "iterative": "#CC79A7",   # reddish purple
    "knn": "#0072B2",                            # blue
    "median": "#009E73", "statistical": "#009E73",  # green
    "rf": "#E69F00",                             # orange
}
# Fallback cycle ordered for maximum separation between adjacent entries,
# so any unknown (user-supplied) strategy label still gets a distinct colour.
_OI_CYCLE = ["#009E73", "#0072B2", "#E69F00", "#CC79A7",
             "#D55E00", "#56B4E9", "#F0E442", "#000000"]


def _label(key: str) -> str:
    return _LABELS.get(key, key)


def _color(key: str, idx: int) -> str:
    if key in _COLORS:
        return _COLORS[key]
    return _OI_CYCLE[idx % len(_OI_CYCLE)]


def _safe(col: str) -> str:
    """Filesystem-safe slug for a column name (keeps [A-Za-z0-9_.-] only)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(col))[:80]


def _build_strategy_meta(imputed: dict) -> tuple[list, dict, dict]:
    """Return (ordered_keys, color_map, label_map) for stable presentation."""
    keys = list(imputed.keys())
    color_map = {k: _color(k, i) for i, k in enumerate(keys)}
    label_map = {k: _label(k) for k in keys}
    return keys, color_map, label_map


# ── data ──

def load_data(base_dir=None, original_path=None, strategy_paths=None,
              strategy_map: dict | None = None):
    """Load the original (pre-imputation) table and one or more imputed tables.

    Two ways to supply data:

    1. Explicit paths (recommended when chaining from the data-imputation skill):
         original_path  -> CSV of the original (pre-imputation) feature table
         strategy_paths -> {label: features.csv path} for each strategy
    2. Directory tree (legacy / standalone):
         base_dir/features/features.csv           (original)
         base_dir/imputed/<strategy>/features.csv  (auto-detected per subdir)
       Pass strategy_map={dir_name: label} to restrict or relabel directories.

    Explicit paths take precedence over the directory tree.
    """
    # ── original (pre-imputation) ──
    if original_path:
        orig = pd.read_csv(original_path)
    elif base_dir:
        orig = pd.read_csv(Path(base_dir) / "features" / "features.csv")
    else:
        raise ValueError(
            "Provide original_path (explicit) or base_dir (directory tree).")

    # ── imputed strategies ──
    imputed: dict[str, pd.DataFrame] = {}
    if strategy_paths:
        for label, p in strategy_paths.items():
            pp = Path(p)
            if pp.exists():
                imputed[label] = pd.read_csv(pp)
    elif strategy_map and base_dir:
        imp_dir = Path(base_dir) / "imputed"
        for dname, label in strategy_map.items():
            p = imp_dir / dname / "features.csv"
            if p.exists():
                imputed[label] = pd.read_csv(p)
    elif base_dir:
        imp_dir = Path(base_dir) / "imputed"
        if imp_dir.exists():
            for sub in sorted(imp_dir.iterdir()):
                if sub.is_dir():
                    p = sub / "features.csv"
                    if p.exists():
                        imputed[sub.name] = pd.read_csv(p)

    if not imputed:
        raise RuntimeError(
            "No imputation strategies resolved. Provide strategy_paths "
            "(explicit) or a base_dir with imputed/<strategy>/features.csv.")
    return orig, imputed


def nan_summary(orig, imputed):
    nan_cols = orig.columns[orig.isna().any()].tolist()
    rows = []
    for col in nan_cols:
        row = {"column": col, "before": int(orig[col].isna().sum()),
               "pct": float(orig[col].isna().mean() * 100)}
        for strat, df in imputed.items():
            row[f"after_{strat}"] = int(df[col].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ── Figure 1: distribution comparison (small-multiples) ──

def figure1_distribution_panel(orig, imputed, out_dir, color_map, label_map,
                                top_n=4, formats=("png", "pdf", "svg"),
                                min_missing_pct=0.0, max_missing_pct=0.95):
    """2×2 grid of histogram+KDE overlays for top-N columns (by missing %)."""
    apply_publication_style()
    summary = nan_summary(orig, imputed)
    summary = summary[summary["before"] > 0]
    # Restrict to a meaningful missing-rate band: too-low = trivial imputation,
    # too-high (e.g. >95%) = almost no observed reference to compare against.
    summary = summary[(summary["pct"] >= min_missing_pct * 100) &
                      (summary["pct"] <= max_missing_pct * 100)]
    # distribution + KDE only make sense for numeric columns; categorical
    # columns with missing values (e.g. "Surface modification") rank at the
    # top by NaN count but must be excluded here.
    summary = summary.sort_values("pct", ascending=False)
    num_cols = [c for c in summary["column"]
                if pd.api.types.is_numeric_dtype(orig[c])]
    cols = num_cols[:top_n]
    if not cols:
        return
    n_cols_disp = min(top_n, len(cols))
    nrows = (n_cols_disp + 1) // 2
    ncols = 2 if n_cols_disp > 1 else 1

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.0 * nrows))
    if n_cols_disp == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, col in enumerate(cols):
        ax = axes[idx]
        n_miss = int(summary.loc[summary["column"] == col, "before"].values[0])
        n_total = len(orig)

        valid = orig[col].dropna()
        if len(valid) > 1:
            ax.hist(valid, bins=min(30, len(valid) // 3), density=True,
                    color="lightgrey", edgecolor="darkgrey", linewidth=0.3,
                    alpha=0.6, label=f"Original (n={len(valid)})")

        for strat, df in imputed.items():
            s = df[col].dropna()
            if len(s) > 1:
                s.plot.kde(ax=ax, color=color_map[strat], lw=1.5,
                           label=label_map[strat])

        all_v = pd.concat([orig[col].dropna()] +
                          [df[col].dropna() for df in imputed.values()])
        if len(all_v) > 1:
            lo, hi = all_v.quantile(0.01), all_v.quantile(0.99)
            span = hi - lo
            if span > 0:
                ax.set_xlim(lo - 0.04 * span, hi + 0.04 * span)

        ax.text(0.97, 0.94, f"{n_miss}/{n_total} NaN ({n_miss/n_total*100:.1f}%)",
                transform=ax.transAxes, fontsize=8, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="lightgrey", alpha=0.9))

        ax.set_xlabel(col[:50], fontsize=9)
        ax.set_ylabel("Density", fontsize=8)
        ax.legend(fontsize=7, loc="upper left", frameon=True,
                  facecolor="white", edgecolor="lightgrey")
        ax.text(-0.08, 1.05, chr(97 + idx), transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="bottom")

    for idx in range(len(cols), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Distribution comparison — original vs imputed",
                 fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figures(fig, out_dir, "fig1_distribution_panel", formats)
    plt.close(fig)


# ── Figure 2: Imputed value comparison (strip + box + fidelity) ──

def figure2_imputed_values(orig, imputed, out_dir, color_map, label_map,
                            formats=("png", "pdf", "svg"),
                            min_missing_pct=0.0, max_missing_pct=0.95):
    """For the top-2 highest-missing% numeric columns: overlay each strategy's
    filled values beside the original observed distribution, plus
    1-Wasserstein distance to truth (lower = better marginal fidelity)."""
    apply_publication_style()
    summary = nan_summary(orig, imputed)
    summary = summary[summary["before"] > 0]
    summary = summary[(summary["pct"] >= min_missing_pct * 100) &
                      (summary["pct"] <= max_missing_pct * 100)]
    summary = summary.sort_values("pct", ascending=False)
    num_cols = [c for c in summary["column"]
                if pd.api.types.is_numeric_dtype(orig[c])]
    top2 = num_cols[:2]
    if len(top2) < 2:
        return

    strategies = list(imputed.keys())
    group_labels = ["Original"] + [label_map[s] for s in strategies]
    group_colors = ["#888888"] + [color_map[s] for s in strategies]

    try:
        from scipy.stats import wasserstein_distance
        _have_w = True
    except Exception:
        _have_w = False

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col in zip(axes, top2):
        nan_mask = orig[col].isna()
        observed = orig[col].dropna().values
        groups_data = [observed]
        w_dist = {}
        for strat in strategies:
            filled = imputed[strat].loc[nan_mask, col].dropna().values
            groups_data.append(filled)
            if _have_w and len(filled) > 1:
                w_dist[strat] = wasserstein_distance(filled, observed)
            else:
                w_dist[strat] = float("nan")

        n_g = len(groups_data)
        for i, data in enumerate(groups_data):
            if len(data) == 0:
                continue
            xx = np.random.normal(i, 0.07, size=len(data))
            ax.scatter(xx, data, s=9, color=group_colors[i], alpha=0.5,
                       edgecolors="white", linewidth=0.3, zorder=3)

        bp = ax.boxplot(groups_data, positions=range(n_g), widths=0.32,
                        showfliers=False, patch_artist=True, zorder=2,
                        medianprops=dict(color="black", linewidth=1.5),
                        boxprops=dict(edgecolor="#333333", linewidth=1.0))
        for patch, c in zip(bp["boxes"], group_colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.35)

        ax.set_xticks(range(n_g))
        ax.set_xticklabels(group_labels, fontsize=8)
        ax.set_xlim(-0.6, n_g - 0.4)
        all_y = np.concatenate(groups_data)
        if len(all_y) > 1:
            ylo, yhi = np.percentile(all_y, 1), np.percentile(all_y, 99)
            yspan = yhi - ylo
            if yspan > 0:
                ax.set_ylim(ylo - 0.06 * yspan, yhi + 0.06 * yspan)

        if _have_w:
            wtxt = "1-Wasserstein vs original:\n" + "\n".join(
                f"  {label_map[s]}: {w_dist[s]:.2f}" for s in strategies)
            ax.text(0.98, 0.97, wtxt, transform=ax.transAxes, fontsize=7.5,
                    va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="lightgrey", alpha=0.9))

        ax.set_ylabel(col[:45], fontsize=9)
        n_miss = int(summary.loc[summary["column"] == col, "before"].values[0])
        ax.set_title(f"{col[:38]} — {n_miss} filled", fontsize=9)
        ax.text(-0.1, 1.05, chr(97 + top2.index(col)),
                transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

    fig.suptitle("Filled values vs original distribution — spread & fidelity",
                 fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figures(fig, out_dir, "fig2_imputed_values", formats)
    plt.close(fig)


# ── Per-column single figures (one file per affected column) ──

def per_column_distribution(orig, imputed, out_dir, color_map, label_map,
                            formats=("png", "pdf", "svg"),
                            min_missing_pct=0.0, max_missing_pct=0.95):
    """One distribution figure per column that has missing values.

    Numeric columns: original histogram + each strategy's KDE overlay (same
    style as figure 1). Categorical columns: per-category count bars (Original
    vs each strategy, with "NaN" shown as its own category). One output file
    per column: `col_<name>_distribution.<fmt>`.
    """
    apply_publication_style()
    summary = nan_summary(orig, imputed)
    summary = summary[summary["before"] > 0]
    summary = summary[(summary["pct"] >= min_missing_pct * 100) &
                      (summary["pct"] <= max_missing_pct * 100)]
    if summary.empty:
        return
    strategies = list(imputed.keys())
    for col in summary["column"]:
        safe = _safe(col)
        n_miss = int(summary.loc[summary["column"] == col, "before"].values[0])
        n_total = len(orig)
        miss_txt = f"{n_miss}/{n_total} NaN ({n_miss / n_total * 100:.1f}%)"
        if pd.api.types.is_numeric_dtype(orig[col]):
            fig, ax = plt.subplots(figsize=(6, 4))
            valid = orig[col].dropna()
            if len(valid) > 1:
                ax.hist(valid, bins=min(30, len(valid) // 3), density=True,
                        color="lightgrey", edgecolor="darkgrey", linewidth=0.3,
                        alpha=0.6, label=f"Original (n={len(valid)})")
            for strat, df in imputed.items():
                s = df[col].dropna()
                if len(s) > 1:
                    s.plot.kde(ax=ax, color=color_map[strat], lw=1.5,
                               label=label_map[strat])
            all_v = pd.concat([orig[col].dropna()] +
                              [df[col].dropna() for df in imputed.values()])
            if len(all_v) > 1:
                lo, hi = all_v.quantile(0.01), all_v.quantile(0.99)
                span = hi - lo
                if span > 0:
                    ax.set_xlim(lo - 0.04 * span, hi + 0.04 * span)
            ax.set_ylabel("Density", fontsize=8)
        else:
            fig, ax = plt.subplots(figsize=(6, 4))
            vcs, labels, colors = [], ["Original"], ["#888888"]
            vcs.append(orig[col].astype("string").fillna("NaN").value_counts())
            for strat in strategies:
                vcs.append(imputed[strat][col].astype("string")
                           .fillna("NaN").value_counts())
                labels.append(label_map[strat])
                colors.append(color_map[strat])
            all_cats = sorted({c for vc in vcs for c in vc.index},
                              key=lambda x: str(x))
            x = np.arange(len(all_cats))
            w = 0.8 / len(vcs)
            for i, vc in enumerate(vcs):
                vals = [int(vc.get(c, 0)) for c in all_cats]
                ax.bar(x + (i - (len(vcs) - 1) / 2) * w, vals, width=w,
                       color=colors[i], label=labels[i], alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels([str(c)[:14] for c in all_cats],
                               rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("Count", fontsize=8)
        ax.text(0.97, 0.94, miss_txt, transform=ax.transAxes, fontsize=8,
                va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="lightgrey", alpha=0.9))
        ax.set_xlabel(col[:50], fontsize=9)
        ax.legend(fontsize=7, loc="upper left", frameon=True,
                  facecolor="white", edgecolor="lightgrey")
        fig.suptitle(f"Distribution — {col[:60]}", fontsize=10,
                     fontweight="bold", y=1.01)
        fig.tight_layout()
        save_figures(fig, out_dir, f"col_{safe}_distribution", formats)
        plt.close(fig)


def per_column_fidelity(orig, imputed, out_dir, color_map, label_map,
                        formats=("png", "pdf", "svg"),
                        min_missing_pct=0.0, max_missing_pct=0.95):
    """One fidelity figure per numeric column that has missing values.

    For each numeric missing column, overlay each strategy's filled values (at
    the original missing positions) beside the original observed distribution,
    annotating the 1-Wasserstein distance to truth. Output file per column:
    `col_<name>_fidelity.<fmt>`. Columns left un-imputed (e.g. skip_columns
    targets) yield no fidelity figure.
    """
    apply_publication_style()
    summary = nan_summary(orig, imputed)
    summary = summary[summary["before"] > 0]
    summary = summary[(summary["pct"] >= min_missing_pct * 100) &
                      (summary["pct"] <= max_missing_pct * 100)]
    summary = summary.sort_values("pct", ascending=False)
    num_cols = [c for c in summary["column"]
                if pd.api.types.is_numeric_dtype(orig[c])]
    if not num_cols:
        return
    strategies = list(imputed.keys())
    try:
        from scipy.stats import wasserstein_distance
        _have_w = True
    except Exception:
        _have_w = False
    for col in num_cols:
        nan_mask = orig[col].isna()
        observed = orig[col].dropna().values
        groups_data, glabels, gcolors = [observed], ["Original"], ["#888888"]
        w_dist = {}
        for strat in strategies:
            filled = imputed[strat].loc[nan_mask, col].dropna().values
            if len(filled) == 0:
                continue
            groups_data.append(filled)
            glabels.append(label_map[strat])
            gcolors.append(color_map[strat])
            if _have_w:
                w_dist[strat] = wasserstein_distance(filled, observed)
        if len(groups_data) < 2:
            continue  # nothing was imputed for this column
        fig, ax = plt.subplots(figsize=(7, 4))
        n_g = len(groups_data)
        for i, data in enumerate(groups_data):
            xx = np.random.normal(i, 0.07, size=len(data))
            ax.scatter(xx, data, s=9, color=gcolors[i], alpha=0.5,
                       edgecolors="white", linewidth=0.3, zorder=3)
        bp = ax.boxplot(groups_data, positions=range(n_g), widths=0.32,
                        showfliers=False, patch_artist=True, zorder=2,
                        medianprops=dict(color="black", linewidth=1.5),
                        boxprops=dict(edgecolor="#333333", linewidth=1.0))
        for patch, c in zip(bp["boxes"], gcolors):
            patch.set_facecolor(c)
            patch.set_alpha(0.35)
        ax.set_xticks(range(n_g))
        ax.set_xticklabels(glabels, fontsize=8)
        ax.set_xlim(-0.6, n_g - 0.4)
        all_y = np.concatenate(groups_data)
        if len(all_y) > 1:
            ylo, yhi = np.percentile(all_y, 1), np.percentile(all_y, 99)
            yspan = yhi - ylo
            if yspan > 0:
                ax.set_ylim(ylo - 0.06 * yspan, yhi + 0.06 * yspan)
        if _have_w and w_dist:
            wtxt = "1-Wasserstein vs original:\n" + "\n".join(
                f"  {label_map[s]}: {w_dist[s]:.2f}" for s in w_dist)
            ax.text(0.98, 0.97, wtxt, transform=ax.transAxes, fontsize=7.5,
                    va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="lightgrey", alpha=0.9))
        n_miss = int(summary.loc[summary["column"] == col, "before"].values[0])
        ax.set_ylabel(col[:45], fontsize=9)
        ax.set_title(f"{col[:38]} — {n_miss} filled", fontsize=9)
        fig.suptitle(f"Filled vs original — {col[:50]}", fontsize=10,
                     fontweight="bold", y=1.01)
        fig.tight_layout()
        save_figures(fig, out_dir, f"col_{_safe(col)}_fidelity", formats)
        plt.close(fig)


# ── orchestrator ──

def plot_all(base_dir="", out_dir="", formats=("png", "pdf", "svg"),
             top_n_dist: int = 4, strategies: dict | None = None,
             original_path=None, strategy_paths=None,
             min_missing_pct: float = 0.0, max_missing_pct: float = 0.95,
             per_column: bool = True):
    """Generate both publication-quality figures + summary CSV.

    Data is resolved by load_data(): explicit original_path + strategy_paths,
    or a base_dir directory tree (with optional strategies map). The
    pre-imputation missing-value overview is NOT generated here — that view
    (missing + mixed-type anomaly, colour-coded) comes from the data-exploration
    skill, which is the single authority computing both masks.
    """
    base = Path(base_dir) if base_dir else None
    out = Path(out_dir) if out_dir else (
        base / "imputation_viz" if base else Path("imputation_viz"))
    out.mkdir(parents=True, exist_ok=True)

    orig, imputed = load_data(base_dir or None, original_path,
                              strategy_paths, strategies)
    if not imputed:
        raise RuntimeError(
            f"No imputed strategies found under {base / 'imputed'} "
            f"(expected sub-dirs containing features.csv).")

    keys, color_map, label_map = _build_strategy_meta(imputed)

    figure1_distribution_panel(orig, imputed, out, color_map, label_map,
                               top_n_dist, formats, min_missing_pct, max_missing_pct)
    figure2_imputed_values(orig, imputed, out, color_map, label_map,
                           formats, min_missing_pct, max_missing_pct)

    if per_column:
        per_column_distribution(orig, imputed, out, color_map, label_map,
                                formats, min_missing_pct, max_missing_pct)
        per_column_fidelity(orig, imputed, out, color_map, label_map,
                            formats, min_missing_pct, max_missing_pct)

    summary = nan_summary(orig, imputed)
    summary = summary[summary["before"] > 0]
    summary = summary[(summary["pct"] >= min_missing_pct * 100) &
                      (summary["pct"] <= max_missing_pct * 100)]
    summary = summary.sort_values("pct", ascending=False)
    summary.to_csv(out / "nan_summary.csv", index=False)

    figures = [str(f) for f in sorted(out.iterdir())
               if f.suffix.lstrip(".") in formats]

    return {
        "nan_summary": summary.to_dict("records"),
        "n_cols_imputed": len(summary),
        "top_columns": summary["column"].tolist(),
        "strategies": keys,
        "figures": figures,
    }


# Public entry-point map consumed by server.build() via utils.plot.load_local_plotting.
_plot = {"plot_all": plot_all}
