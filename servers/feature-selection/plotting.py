"""feature-selection skill - local plotting (loaded via load_local_plotting).

Renders the ranking bar chart for each method. Kept separate from core.py so
matplotlib never enters the compute path; the server layer calls
``plot_ranking_bar`` after a selection endpoint returns. Uses the sanctioned
``utils.plot`` helpers (Agg backend, publication style, CB palette, multi-format
save) - never hand-rolled ``savefig``.
"""
from utils.plot import (plt, save_figures, apply_publication_style,
                        CB_PALETTE, ensure_agg_backend, sanitize_label)
from pathlib import Path
import pandas as pd
import numpy as np


def _safe(name: str) -> str:
    """Filesystem-safe slug for a method / column label."""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name))


def plot_ranking_bar(ranking_csv: str, method: str, out_dir: str,
                     top_n: int = 30, ylabel: str = "score") -> dict:
    """Render the top-N features of ``ranking.csv`` as a horizontal bar chart.

    Reads the already-written ``ranking.csv`` (rank-sorted, best first), draws
    the top ``top_n`` features, and saves PNG + PDF + SVG via ``save_figures``.

    Returns ``{fmt: absolute_path}`` for the saved figure(s).
    """
    ensure_agg_backend()
    apply_publication_style()
    df = pd.read_csv(ranking_csv)
    top = df.head(int(top_n)).iloc[::-1]  # best on top
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(top))))
    labels = [sanitize_label(str(x)) for x in top["feature"].tolist()]
    ax.barh(labels, top["score"].values, color=CB_PALETTE[0])
    ax.set_xlabel(sanitize_label(ylabel))
    ax.set_ylabel("feature")
    ax.set_title(f"{method} ranking (top {len(top)})")
    fig.tight_layout()
    name = f"{_safe(method)}_ranking_bar"
    out = save_figures(fig, out_dir, name, formats=("png", "pdf", "svg"))
    plt.close(fig)
    return out


def plot_lasso_tripanel(out_dir: str, cv_folds: int = 5,
                             svm_rfe_top: int = 20) -> dict:
    """Render the glmnet-style LASSO three-panel figure from on-disk artifacts.

    Reads ``lasso_coefs.csv`` (feature x lambda coefficient matrix),
    ``lasso_cv_curve.csv`` (C, mean_score, std_error, cv_error), and
    ``lasso_selected.json`` (c_path, lambda_min/1se C, svm_rfe_top,
    overlap) written by ``FeatureSelector.fs_lasso``. Draws:
      (A) coefficient path  x = -log(lambda) = log(C), one curve per feature;
      (B) K-fold CV curve (Mean +/- 1 SE) with lambda.min (red) / lambda.1se
          (blue) marked;
      (C) SVM-RFE top-K features, green iff also selected by LASSO lambda.1se
          - an independent linear parallel check.

    Returns ``{fmt: absolute_path}`` for the saved figure(s).
    """
    import json as _json
    ensure_agg_backend()
    apply_publication_style()
    out = Path(out_dir)
    sel = _json.load(open(out / "lasso_selected.json"))
    coef_df = pd.read_csv(out / "lasso_coefs.csv", index_col=0)
    cv_df = pd.read_csv(out / "lasso_cv_curve.csv")
    feat_cols = list(coef_df.index)
    coefs = coef_df.values
    c_path = np.array(sel["c_path"], dtype=float)
    x = np.log(c_path)
    lam_min = float(sel["lambda_min"]["C"])
    lam_1se = float(sel["lambda_1se"]["C"])
    sel_1se = set(sel["lambda_1se"]["selected"])
    svm_top = sel["svm_rfe_top"]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))

    # (A) coefficient path
    ax = axes[0]
    fin = np.abs(coefs[:, -1])
    order = np.argsort(fin)[::-1]
    cmap = plt.get_cmap("viridis")
    norm = fin[order].max() + 1e-12
    for i in order:
        ax.plot(x, coefs[i], lw=0.6, alpha=0.55, color=cmap(fin[i] / norm))
    ax.axvline(np.log(lam_min), color="red", ls="--", lw=1.4, alpha=0.9)
    ax.axvline(np.log(lam_1se), color="blue", ls="--", lw=1.4, alpha=0.9)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("-log(λ)  (= log C)")
    ax.set_ylabel("LASSO coefficient")
    ax.set_title("(A) LASSO coefficient path\n(each curve = one candidate feature)")
    ax.text(np.log(lam_min), ax.get_ylim()[1] * 0.9, " λ.min",
            color="red", fontsize=9, va="top")
    ax.text(np.log(lam_1se), ax.get_ylim()[1] * 0.78, " λ.1se",
            color="blue", fontsize=9, va="top")

    # (B) CV curve with 1-SE band
    ax = axes[1]
    xcv = np.log(cv_df["C"].values)
    ycv = cv_df["cv_error"].values
    se = cv_df["std_error"].values
    ax.plot(xcv, ycv, "-o", color="black", ms=4, lw=1.3, label="CV error")
    ax.fill_between(xcv, ycv - se, ycv + se, color="gray", alpha=0.3,
                    label="±1 SE")
    ax.axvline(np.log(lam_min), color="red", ls="--", lw=1.4)
    ax.axvline(np.log(lam_1se), color="blue", ls="--", lw=1.4)
    ax.set_xlabel("-log(λ)  (= log C)")
    ax.set_ylabel("CV error (1−AUC / −neg_MSE)")
    ax.set_title(f"(B) {int(cv_folds)}-fold CV curve\nred=λ.min, blue=λ.1se")
    ax.legend(fontsize=8, loc="upper right")

    # (C) SVM-RFE parallel validation
    ax = axes[2]
    topK = min(int(svm_rfe_top), len(svm_top))
    top_feats = svm_top[:topK]
    vals = list(range(topK))[::-1]
    cols = ["#2ca02c" if f in sel_1se else "#bcbcbc" for f in top_feats]
    ax.barh(vals, [1] * topK, color=cols)
    ax.set_yticks(vals)
    ax.set_yticklabels([sanitize_label(str(f)) for f in top_feats], fontsize=7)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([])
    ov = sel.get("overlap", {}).get(f"svm_top{topK}_vs_lasso_1se", {})
    n_ov = ov.get("n_intersection", 0)
    ax.set_title(f"(C) SVM-RFE top {topK}\n"
                 f"(green = also selected by LASSO λ.1se; overlap={n_ov}/{topK})")
    ax.text(0.02, topK - 1, "green = in LASSO(1se)", fontsize=7,
            color="#2ca02c", va="top")

    fig.tight_layout()
    name = "lasso_tripanel"
    out = save_figures(fig, out_dir, name, formats=("png", "pdf", "svg"))
    plt.close(fig)
    return out


def plot_rfe_cv_curve(out_dir: str) -> dict:
    """Render the RFECV cross-validated "score vs n_features" process curve.

    Reads ``rfe_cv_curve.csv`` (C, n_features, mean_score, std_error) and
    ``rfe_selected.json`` (best_C, scorer, optimal_n_features, swept) written by
    ``FeatureSelector.fs_svm_rfe``. Draws, for each swept C, the CV score as a
    function of the number of features retained; the best C is highlighted in
    red with its +/-1 SE band, and the auto-selected optimal feature count is
    marked with a dashed vertical line. This is the SVM-RFE analog of the LASSO
    CV panel - it visualises the *whole selection process*, not just the final
    ranking.

    Returns ``{fmt: absolute_path}`` for the saved figure(s). If no process
    curve exists (fixed n_features_to_select branch), a placeholder text figure
    is produced so the caller never crashes.
    """
    import json as _json
    ensure_agg_backend()
    apply_publication_style()
    out = Path(out_dir)
    sel_path = out / "rfe_selected.json"
    curve_path = out / "rfe_cv_curve.csv"
    df = pd.read_csv(curve_path) if curve_path.exists() else pd.DataFrame()
    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "no CV process curve\n(fixed n_features_to_select)",
                ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        out = save_figures(fig, out_dir, "rfe_cv_curve",
                           formats=("png", "pdf", "svg"))
        plt.close(fig)
        return out
    if sel_path.exists():
        sel = _json.load(open(sel_path))
        best_C = float(sel.get("best_C", df["C"].iloc[0]))
        scorer = sel.get("scorer", "score")
        opt_n = int(sel.get("optimal_n_features", -1))
        swept = bool(sel.get("swept", False))
    else:
        best_C = float(df["C"].iloc[0])
        scorer = "score"
        opt_n = -1
        swept = False

    fig, ax = plt.subplots(figsize=(10, 6))
    seen = set()
    for c in df["C"].unique():
        sub = df[df["C"] == c].sort_values("n_features")
        is_best = abs(float(c) - best_C) < 1e-9
        if is_best:
            ax.plot(sub["n_features"], sub["mean_score"], "-o", color="red",
                    lw=2.0, ms=4, label=f"best C={best_C:.3g}")
            ax.fill_between(sub["n_features"],
                           sub["mean_score"] - sub["std_error"],
                           sub["mean_score"] + sub["std_error"],
                           color="red", alpha=0.25)
        else:
            ax.plot(sub["n_features"], sub["mean_score"], "-", color="gray",
                    lw=0.7, alpha=0.6)
        seen.add(is_best)
    if swept and len(seen) > 1:
        ax.legend(fontsize=8, loc="best")
    if opt_n > 0:
        ax.axvline(opt_n, color="red", ls="--", lw=1.4)
        ax.text(opt_n, ax.get_ylim()[1] * 0.92, f"  optimal n={opt_n}",
                color="red", fontsize=9, va="top")
    ax.set_xlabel("number of features retained")
    ax.set_ylabel(f"CV {sanitize_label(scorer)}")
    ax.set_title("SVM-RFE (RFECV) cross-validated selection curve"
                 + ("  -  C sweep" if swept else ""))
    fig.tight_layout()
    out = save_figures(fig, out_dir, "rfe_cv_curve",
                       formats=("png", "pdf", "svg"))
    plt.close(fig)
    return out


def plot_regularization_compare(out_dir: str) -> dict:
    """Render the Ridge / Lasso / ElasticNet generalization-performance curve.

    Reads ``regularization_compare.csv`` (columns: alpha, log10_alpha, ridge,
    lasso, elasticnet) written by ``FeatureSelector.fs_regularization_compare``.
    Plots the test metric (R^2 for regression, accuracy for classification, read
    from ``summary.json``) of the three linear regularizers against log10(alpha)
    on one panel - the article-style "regularization path" of predictive
    performance. The best alpha per regularizer is ringed.

    Returns ``{fmt: absolute_path}`` for the saved figure(s).
    """
    import json as _json
    ensure_agg_backend()
    apply_publication_style()
    out = Path(out_dir)
    df = pd.read_csv(out / "regularization_compare.csv")
    summary = _json.load(open(out / "summary.json"))
    scoring = summary.get("scoring", "r2")
    metric = "test R\u00b2" if scoring == "r2" else "accuracy"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(df["log10_alpha"], df["ridge"], "-o", color=CB_PALETTE[0],
            ms=4, lw=1.8, label="Ridge (L2)")
    ax.plot(df["log10_alpha"], df["lasso"], "-s", color=CB_PALETTE[1],
            ms=4, lw=1.8, label="Lasso (L1)")
    ax.plot(df["log10_alpha"], df["elasticnet"], "-^", color=CB_PALETTE[2],
            ms=4, lw=1.8, label="ElasticNet (L1+L2)")
    for col in ("ridge", "lasso", "elasticnet"):
        i = int(np.argmax(df[col].values))
        ax.scatter([df["log10_alpha"].iloc[i]], [df[col].iloc[i]],
                   s=130, facecolors="none", edgecolors="black", zorder=5)
    ax.set_xlabel("log10(\u03b1)   (regularization strength)")
    ax.set_ylabel(metric)
    ax.set_title("Regularization comparison\n(Ridge / Lasso / ElasticNet vs \u03b1)")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_paths = save_figures(fig, out_dir, "regularization_compare",
                             formats=("png", "pdf", "svg"))
    plt.close(fig)
    return out_paths


_plot = {"plot_ranking_bar": plot_ranking_bar,
         "plot_lasso_tripanel": plot_lasso_tripanel,
         "plot_rfe_cv_curve": plot_rfe_cv_curve,
         "plot_regularization_compare": plot_regularization_compare}
