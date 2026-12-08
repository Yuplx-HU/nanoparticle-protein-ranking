"""Dimensionality-reduction plotting — journal-grade 2D projections.

Methods
-------
* PCA           — 2D projection; axes labelled with explained variance;
                  optional biplot arrows + 95% confidence ellipses.
* KernelPCA     — non-linear RBF kernel PCA.
* Isomap        — geodesic neighbourhood preservation.
* MDS           — classical multi-dimensional scaling.
* t-SNE         — stochastic neighbour embedding.
* UMAP          — uniform manifold approximation and projection.

Every method projects a purely-numeric feature table ``X`` into 2D and
scatters it, optionally coloured by a target:

* classification -> Okabe-Ito colourblind-safe palette, optional 95%
  confidence ellipses, framed legend.
* regression     -> ``viridis`` continuous colormap with a colorbar.

A scree plot (per-PC explained variance) and a multi-method comparison
grid are also provided.

Style follows bioinformatics-journal conventions via
``utils.plot.apply_publication_style`` (clean sans-serif, colourblind-safe
palette, 300 DPI). Heavy deps (sklearn, umap) are imported *lazily* inside
the functions so merely importing this module never fails on a missing
optional dependency.
"""

import os

import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from utils.plot import plt, save_figure, save_figures, CB_PALETTE, apply_publication_style

apply_publication_style()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_result(paths: dict, extra: dict | None = None) -> dict:
    """Turn a ``{fmt: path}`` map into a result dict (always with ``figure``)."""
    r = {"figure": paths["png"]}
    for k in ("pdf", "svg"):
        if k in paths:
            r[k] = paths[k]
    if extra:
        r.update(extra)
    return r


def _prepare_X(X: pd.DataFrame, y: pd.Series = None):
    """Keep numeric columns only and drop rows containing NaN (aligned with y).

    PCA / t-SNE / UMAP all crash on non-numeric or missing values, so we
    sanitise up front and report what was removed. ``y`` is reindexed to the
    surviving rows so the embedding and target stay aligned.
    """
    Xn = X.select_dtypes(include=[np.number])
    dropped_cols = set(X.columns) - set(Xn.columns)
    if dropped_cols:
        preview = sorted(dropped_cols)[:5]
        tail = "..." if len(dropped_cols) > 5 else ""
        print(f"[dim-reduction] dropped {len(dropped_cols)} non-numeric "
              f"column(s): {preview}{tail}")
    n0 = len(Xn)
    Xn = Xn.dropna()
    if len(Xn) < n0:
        print(f"[dim-reduction] dropped {n0 - len(Xn)} row(s) with NaN "
              f"({n0} -> {len(Xn)})")
    if Xn.shape[1] == 0:
        raise ValueError("No numeric columns left after cleaning X.")
    if Xn.shape[0] < 2:
        raise ValueError("Fewer than 2 valid rows after cleaning X.")
    if y is not None:
        y = y.reindex(Xn.index)
    # Z-score normalise so that no single high-variance feature dominates
    # the projection (standard practice for journal-grade PCA/t-SNE/UMAP).
    from sklearn.preprocessing import StandardScaler
    Xn = pd.DataFrame(
        StandardScaler().fit_transform(Xn), index=Xn.index, columns=Xn.columns,
    )
    return Xn, y


def _confidence_ellipse(ax, x, y, n_std: float = 2.0, **kwargs):
    """Draw an n_std-sigma confidence ellipse (≈95% under normality for n_std=2)."""
    if x.size < 3:
        return None
    cov = np.cov(x, y)
    if np.any(np.isnan(cov)) or np.any(np.isinf(cov)):
        return None
    if cov[0, 0] <= 0 or cov[1, 1] <= 0:
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    theta = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    center = (np.mean(x), np.mean(y))
    width = 2 * n_std * np.sqrt(eigvals[0])
    height = 2 * n_std * np.sqrt(eigvals[1])
    ell = Ellipse(xy=center, width=max(width, 1e-6), height=max(height, 1e-6),
                  angle=theta, **kwargs)
    ax.add_patch(ell)
    return ell


def _plot_embedding(ax, emb, y, task_type, labels, xlabel, ylabel, title,
                    ellipses: bool = False, legend: bool = True) -> None:
    """Core scatter renderer shared by every projection method."""
    x, yc = emb[:, 0], emb[:, 1]

    if y is None:
        ax.scatter(x, yc, s=34, c="#56B4E9", alpha=0.75,
                   edgecolors="white", linewidth=0.3)
    elif task_type == "regression":
        sc = ax.scatter(x, yc, c=y, cmap="viridis", s=34, alpha=0.82,
                        edgecolors="white", linewidth=0.3)
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Target", fontsize=9)
        cb.ax.tick_params(labelsize=8)
    else:  # classification
        classes = np.unique(y)
        n_colors = len(CB_PALETTE)
        for i, cls in enumerate(classes):
            mask = y == cls
            color = CB_PALETTE[i % n_colors]
            name = labels[i] if (labels and i < len(labels)) else str(cls)
            ax.scatter(x[mask], yc[mask], s=34, c=[color], label=name,
                       alpha=0.85, edgecolors="black", linewidth=0.4)
            if ellipses and mask.sum() >= 3:
                _confidence_ellipse(ax, x[mask], yc[mask], n_std=2.0,
                                    edgecolor=color, linewidth=1.3,
                                    linestyle="--", facecolor="none", alpha=0.7)
        if legend:
            ax.legend(fontsize=8, frameon=False, loc="best", markerscale=1.2)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _embed(method: str, Xn: pd.DataFrame, **kw):
    """Fit a sklearn 2D embedder and return the projection (lazy import)."""
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.manifold import TSNE, Isomap, MDS
    if method == "pca":
        return PCA(n_components=2, random_state=kw.get("random_state", 1412)).fit_transform(Xn)
    if method == "kernel_pca":
        return KernelPCA(n_components=2, kernel="rbf",
                         random_state=kw.get("random_state", 1412)).fit_transform(Xn)
    if method == "isomap":
        return Isomap(n_neighbors=kw.get("n_neighbors", 10),
                      n_components=2).fit_transform(Xn)
    if method == "mds":
        return MDS(n_components=2, random_state=kw.get("random_state", 1412),
                   normalized_stress="auto").fit_transform(Xn)
    if method == "tsne":
        perp = min(int(kw.get("perplexity", 30)), max(2, Xn.shape[0] - 1))
        return TSNE(n_components=2, perplexity=perp,
                    random_state=kw.get("random_state", 1412),
                    max_iter=1000).fit_transform(Xn)
    raise ValueError(f"Unknown method '{method}'")


def _embed_umap(Xn: pd.DataFrame, n_neighbors: int = 15, min_dist: float = 0.1,
                random_state: int = 1412):
    """Fit UMAP (lazy import — requires the optional ``umap-learn`` extra)."""
    import umap
    return umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
                     random_state=random_state).fit_transform(Xn)


def _add_biplot(ax, pca, Xn: pd.DataFrame, top_features: int = 8) -> None:
    """Overlay the strongest feature loadings as arrows on a PCA scatter."""
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    norms = np.linalg.norm(loadings, axis=1)
    top = np.argsort(norms)[::-1][:top_features]
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    sx = (xlim[1] - xlim[0]) * 0.30
    sy = (ylim[1] - ylim[0]) * 0.30
    head = 0.02 * max(sx, sy)
    for i in top:
        vx, vy = loadings[i]
        ax.arrow(0, 0, vx * sx, vy * sy, color="#333333", width=0.0022,
                 head_width=head, length_includes_head=True, alpha=0.85, zorder=5)
        ax.text(vx * sx * 1.12, vy * sy * 1.12, Xn.columns[i], color="#333333",
                fontsize=8, ha="center", va="center", zorder=6)


def _write_loadings(pca, Xn: pd.DataFrame, out_dir: str, name: str) -> str:
    load = pd.DataFrame(pca.components_[:2].T, index=Xn.columns,
                        columns=["PC1", "PC2"])
    load["norm"] = np.linalg.norm(load.values, axis=1)
    load = load.sort_values("norm", ascending=False)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}_loadings.csv")
    load.to_csv(path)
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
# Public plotting functions (each returns {figure, pdf, svg, [table]})
# ---------------------------------------------------------------------------

def plot_pca_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                labels: list = None, biplot: bool = True, ellipses: bool = False,
                top_features: int = 8, random_state: int = 1412,
                save_figure_dir: str = "output/figures/", save_figure_name: str = "pca_2d",
                formats: tuple = ("png", "pdf", "svg")) -> dict:
    """PCA 2D scatter with variance-labelled axes; optional biplot + ellipses."""
    from sklearn.decomposition import PCA
    Xn, y = _prepare_X(X, y)
    pca = PCA(n_components=2, random_state=random_state)
    emb = pca.fit_transform(Xn)
    ratio = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels,
                    f"PC1 ({ratio[0] * 100:.1f}%)", f"PC2 ({ratio[1] * 100:.1f}%)",
                    f"PCA — {ratio[:2].sum() * 100:.1f}% variance",
                    ellipses=ellipses, legend=(y is not None))
    if biplot:
        _add_biplot(ax, pca, Xn, top_features)
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    table = _write_loadings(pca, Xn, save_figure_dir, save_figure_name)
    return _as_result(paths, {"table": table})


def plot_kernel_pca_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                       labels: list = None, random_state: int = 1412,
                       save_figure_dir: str = "output/figures/", save_figure_name: str = "kernel_pca_2d",
                       formats: tuple = ("png", "pdf", "svg")) -> dict:
    """Kernel PCA (RBF) 2D scatter."""
    Xn, y = _prepare_X(X, y)
    emb = _embed("kernel_pca", Xn, random_state=random_state)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels, "KPCA 1", "KPCA 2",
                    "Kernel PCA (RBF)", ellipses=False, legend=(y is not None))
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


def plot_isomap_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                  labels: list = None, n_neighbors: int = 10,
                  save_figure_dir: str = "output/figures/", save_figure_name: str = "isomap_2d",
                  formats: tuple = ("png", "pdf", "svg")) -> dict:
    """Isomap 2D scatter."""
    Xn, y = _prepare_X(X, y)
    emb = _embed("isomap", Xn, n_neighbors=n_neighbors)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels, "Isomap 1", "Isomap 2",
                    f"Isomap (n={n_neighbors})", ellipses=False, legend=(y is not None))
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


def plot_mds_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                labels: list = None, random_state: int = 1412,
                save_figure_dir: str = "output/figures/", save_figure_name: str = "mds_2d",
                formats: tuple = ("png", "pdf", "svg")) -> dict:
    """Classical MDS 2D scatter."""
    Xn, y = _prepare_X(X, y)
    emb = _embed("mds", Xn, random_state=random_state)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels, "MDS 1", "MDS 2",
                    "MDS", ellipses=False, legend=(y is not None))
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


def plot_tsne_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                 labels: list = None, perplexity: int = 30, random_state: int = 1412,
                 save_figure_dir: str = "output/figures/", save_figure_name: str = "tsne_2d",
                 formats: tuple = ("png", "pdf", "svg")) -> dict:
    """t-SNE 2D scatter (coloured by y if given)."""
    Xn, y = _prepare_X(X, y)
    emb = _embed("tsne", Xn, perplexity=perplexity, random_state=random_state)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels, "t-SNE 1", "t-SNE 2",
                    f"t-SNE (perplexity={perplexity})",
                    ellipses=False, legend=(y is not None))
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


def plot_umap_2d(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                 labels: list = None, n_neighbors: int = 15, min_dist: float = 0.1,
                 random_state: int = 1412,
                 save_figure_dir: str = "output/figures/", save_figure_name: str = "umap_2d",
                 formats: tuple = ("png", "pdf", "svg")) -> dict:
    """UMAP 2D scatter (coloured by y if given)."""
    Xn, y = _prepare_X(X, y)
    emb = _embed_umap(Xn, n_neighbors, min_dist, random_state)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    _plot_embedding(ax, emb, y, task_type, labels, "UMAP 1", "UMAP 2",
                    f"UMAP (n={n_neighbors}, min_dist={min_dist})",
                    ellipses=False, legend=(y is not None))
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


def plot_scree(X: pd.DataFrame, n_components: int = 20,
               save_figure_dir: str = "output/figures/", save_figure_name: str = "pca_scree",
               formats: tuple = ("png", "pdf", "svg")) -> dict:
    """PCA scree plot: per-PC explained variance (bars) + cumulative (line)."""
    from sklearn.decomposition import PCA
    Xn, _ = _prepare_X(X)
    n = min(n_components, Xn.shape[1], Xn.shape[0] - 1)
    pca = PCA(n_components=n).fit(Xn)
    ratio = pca.explained_variance_ratio_ * 100
    cum = np.cumsum(ratio)
    xs = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.bar(xs, ratio, color=CB_PALETTE[1], alpha=0.85, label="Individual")
    ax2 = ax.twinx()
    ax2.plot(xs, cum, color=CB_PALETTE[5], marker="o", ms=4, linewidth=1.5,
             label="Cumulative")
    ax.set_xlabel("Principal Component", fontsize=10)
    ax.set_ylabel("Explained variance (%)", fontsize=10)
    ax2.set_ylabel("Cumulative (%)", fontsize=10)
    ax.set_title("PCA Scree Plot", fontsize=12, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax2.tick_params(labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="center right")
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)

    vt = pd.DataFrame({"PC": xs, "individual_pct": ratio, "cumulative_pct": cum})
    os.makedirs(save_figure_dir, exist_ok=True)
    vpath = os.path.join(save_figure_dir, f"{save_figure_name}_variance.csv")
    vt.to_csv(vpath, index=False)
    return _as_result(paths, {"table": os.path.abspath(vpath)})


def plot_reduction_grid(X: pd.DataFrame, y: pd.Series = None, task_type: str = "classification",
                        labels: list = None,
                        methods: tuple = ("pca", "kernel_pca", "isomap", "mds", "tsne", "umap"),
                        perplexity: int = 30, n_neighbors: int = 15, min_dist: float = 0.1,
                        random_state: int = 1412,
                        save_figure_dir: str = "output/figures/", save_figure_name: str = "reduction_grid",
                        formats: tuple = ("png", "pdf", "svg")) -> dict:
    """Compare several 2D projections in one grid (shared colouring)."""
    Xn, y = _prepare_X(X, y)
    fns = {
        "pca": lambda: _embed("pca", Xn, random_state=random_state),
        "kernel_pca": lambda: _embed("kernel_pca", Xn, random_state=random_state),
        "isomap": lambda: _embed("isomap", Xn, n_neighbors=n_neighbors),
        "mds": lambda: _embed("mds", Xn, random_state=random_state),
        "tsne": lambda: _embed("tsne", Xn, perplexity=perplexity, random_state=random_state),
        "umap": lambda: _embed_umap(Xn, n_neighbors, min_dist, random_state),
    }
    valid = [m for m in methods if m in fns]
    if not valid:
        raise ValueError("No valid methods requested.")

    n = len(valid)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.4 * nrows),
                             squeeze=False)
    axes = axes.ravel()

    from sklearn.decomposition import PCA
    for idx, m in enumerate(valid):
        ax = axes[idx]
        emb = fns[m]()
        if m == "pca":
            p = PCA(n_components=2, random_state=random_state).fit(Xn)
            r = p.explained_variance_ratio_
            xl, yl = f"PC1 ({r[0] * 100:.1f}%)", f"PC2 ({r[1] * 100:.1f}%)"
        else:
            xl, yl = f"{m.upper()} 1", f"{m.upper()} 2"
        _plot_embedding(ax, emb, y, task_type, labels, xl, yl, m.upper(),
                        ellipses=False, legend=(y is not None))

    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Dimensionality Reduction Comparison", fontsize=13,
                 fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    plt.close(fig)
    return _as_result(paths)


# Public entry-point map consumed by server.build() via utils.plot.load_local_plotting.
_plot = {
    "pca_2d": plot_pca_2d,
    "kernel_pca_2d": plot_kernel_pca_2d,
    "isomap_2d": plot_isomap_2d,
    "mds_2d": plot_mds_2d,
    "tsne_2d": plot_tsne_2d,
    "umap_2d": plot_umap_2d,
    "scree": plot_scree,
    "reduction_grid": plot_reduction_grid,
}
