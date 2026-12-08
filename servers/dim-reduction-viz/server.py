"""dim-reduction-viz skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — initialise the plotting module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Input contract (file-based): CSV paths for data, figure paths returned.
    X_path, y_path           — CSV files (y = first column; optional)
    labels_json              — optional JSON list of class label strings
    task_type                — "classification" | "regression"
    methods                  — comma-separated projection list (grid only)
    biplot / ellipses        — bools (PCA only)
    perplexity / n_neighbors / min_dist / random_state — algorithm knobs
    formats                  — comma-separated output formats (png,pdf,svg)
    out_dir, name            — figure output location / filename stem

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

import json
from pathlib import Path

from utils.env import env_getter
from utils.params import parse_int, parse_float
from utils.data import read_table, load_target_series
from utils.state import ensure_built
from utils.plot import load_local_plotting, DEFAULT_FIGURE_DIR

_plot = None
_ready = False


# ============================================================================
#  Plugin exports (called by gateway or standalone)
# ============================================================================

def build(skill_dir: Path, env: dict[str, str] | None = None) -> None:
    """Initialise the dimensionality-reduction plotting module."""
    global _plot
    _env = env_getter(env)
    _plot = load_local_plotting(skill_dir)


def _check():
    ensure_built(_plot, "dim-reduction-viz")


# ============================================================================
#  IO helpers
# ============================================================================

def _parse_labels(labels_json: str):
    return json.loads(labels_json) if labels_json else None


def _parse_seq(value, default):
    """Parse a comma-separated string into a tuple; empty -> default."""
    if value is None or value == "":
        return default
    return tuple(x.strip() for x in str(value).split(",") if x.strip())


def parse_bool(value, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "t", "y")


# ============================================================================
#  Shared business logic
# ============================================================================

DEFAULT_FORMATS = ("png", "pdf", "svg")


def _pca_2d(X_path, y_path, task_type, labels_json, biplot, ellipses,
            top_features, random_state, out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["pca_2d"](X, y, task_type, labels, biplot, ellipses,
                            top_features, random_state, out_dir, name, formats)


def _kernel_pca_2d(X_path, y_path, task_type, labels_json, random_state,
                   out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["kernel_pca_2d"](X, y, task_type, labels, random_state,
                                   out_dir, name, formats)


def _isomap_2d(X_path, y_path, task_type, labels_json, n_neighbors,
               out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["isomap_2d"](X, y, task_type, labels, n_neighbors,
                               out_dir, name, formats)


def _mds_2d(X_path, y_path, task_type, labels_json, random_state,
            out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["mds_2d"](X, y, task_type, labels, random_state,
                            out_dir, name, formats)


def _tsne_2d(X_path, y_path, task_type, labels_json, perplexity, random_state,
             out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["tsne_2d"](X, y, task_type, labels, perplexity, random_state,
                             out_dir, name, formats)


def _umap_2d(X_path, y_path, task_type, labels_json, n_neighbors, min_dist,
             random_state, out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["umap_2d"](X, y, task_type, labels, n_neighbors, min_dist,
                             random_state, out_dir, name, formats)


def _scree(X_path, n_components, out_dir, name, formats):
    _check()
    X = read_table(X_path)
    return _plot["scree"](X, n_components, out_dir, name, formats)


def _reduction_grid(X_path, y_path, task_type, labels_json, methods, perplexity,
                    n_neighbors, min_dist, random_state, out_dir, name, formats):
    _check()
    X = read_table(X_path)
    y = load_target_series(y_path) if y_path else None
    labels = _parse_labels(labels_json)
    return _plot["reduction_grid"](X, y, task_type, labels, methods, perplexity,
                                    n_neighbors, min_dist, random_state,
                                    out_dir, name, formats)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def viz_pca_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                   labels_json: str = "", biplot: bool = True, ellipses: bool = False,
                   top_features: int = 8, random_state: int = 1412,
                   out_dir: str = DEFAULT_FIGURE_DIR, name: str = "pca_2d",
                   formats: str = "png,pdf,svg") -> dict:
        """PCA 2D scatter with variance-labelled axes; optional biplot arrows + 95% ellipses."""
        return _pca_2d(X_path, y_path, task_type, labels_json, biplot, ellipses,
                       top_features, random_state, out_dir, name,
                       _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_kernel_pca_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                          labels_json: str = "", random_state: int = 1412,
                          out_dir: str = DEFAULT_FIGURE_DIR, name: str = "kernel_pca_2d",
                          formats: str = "png,pdf,svg") -> dict:
        """Kernel PCA (RBF) 2D scatter."""
        return _kernel_pca_2d(X_path, y_path, task_type, labels_json, random_state,
                               out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_isomap_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                     labels_json: str = "", n_neighbors: int = 10,
                     out_dir: str = DEFAULT_FIGURE_DIR, name: str = "isomap_2d",
                     formats: str = "png,pdf,svg") -> dict:
        """Isomap 2D scatter."""
        return _isomap_2d(X_path, y_path, task_type, labels_json, n_neighbors,
                          out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_mds_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                   labels_json: str = "", random_state: int = 1412,
                   out_dir: str = DEFAULT_FIGURE_DIR, name: str = "mds_2d",
                   formats: str = "png,pdf,svg") -> dict:
        """Classical MDS 2D scatter."""
        return _mds_2d(X_path, y_path, task_type, labels_json, random_state,
                       out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_tsne_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                    labels_json: str = "", perplexity: int = 30, random_state: int = 1412,
                    out_dir: str = DEFAULT_FIGURE_DIR, name: str = "tsne_2d",
                    formats: str = "png,pdf,svg") -> dict:
        """t-SNE 2D scatter (colored by y if given; classification or regression)."""
        return _tsne_2d(X_path, y_path, task_type, labels_json, perplexity,
                        random_state, out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_umap_2d(X_path: str, y_path: str = "", task_type: str = "classification",
                    labels_json: str = "", n_neighbors: int = 15, min_dist: float = 0.1,
                    random_state: int = 1412,
                    out_dir: str = DEFAULT_FIGURE_DIR, name: str = "umap_2d",
                    formats: str = "png,pdf,svg") -> dict:
        """UMAP 2D scatter (colored by y if given; classification or regression)."""
        return _umap_2d(X_path, y_path, task_type, labels_json, n_neighbors, min_dist,
                        random_state, out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_scree(X_path: str, n_components: int = 20,
                  out_dir: str = DEFAULT_FIGURE_DIR, name: str = "pca_scree",
                  formats: str = "png,pdf,svg") -> dict:
        """PCA scree plot: per-PC explained variance + cumulative curve."""
        return _scree(X_path, n_components, out_dir, name,
                      _parse_seq(formats, DEFAULT_FORMATS))

    @mcp.tool()
    def viz_reduction_grid(X_path: str, y_path: str = "", task_type: str = "classification",
                           labels_json: str = "",
                           methods: str = "pca,kernel_pca,isomap,mds,tsne,umap",
                           perplexity: int = 30, n_neighbors: int = 15, min_dist: float = 0.1,
                           random_state: int = 1412,
                           out_dir: str = DEFAULT_FIGURE_DIR, name: str = "reduction_grid",
                           formats: str = "png,pdf,svg") -> dict:
        """Compare several 2D projections in one grid (shared coloring)."""
        return _reduction_grid(X_path, y_path, task_type, labels_json,
                               _parse_seq(methods, ("pca", "kernel_pca", "isomap",
                                                    "mds", "tsne", "umap")),
                               perplexity, n_neighbors, min_dist, random_state,
                               out_dir, name, _parse_seq(formats, DEFAULT_FORMATS))


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()
    D = DEFAULT_FIGURE_DIR
    F = "png,pdf,svg"
    return {
        "/viz_pca_2d": lambda p, b: _pca_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_bool(p.get("biplot", b.get("biplot", "")), True),
            parse_bool(p.get("ellipses", b.get("ellipses", "")), False),
            parse_int(p.get("top_features", b.get("top_features", 8)), name="top_features"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "pca_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_kernel_pca_2d": lambda p, b: _kernel_pca_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "kernel_pca_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_isomap_2d": lambda p, b: _isomap_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_int(p.get("n_neighbors", b.get("n_neighbors", 10)), name="n_neighbors"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "isomap_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_mds_2d": lambda p, b: _mds_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "mds_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_tsne_2d": lambda p, b: _tsne_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_int(p.get("perplexity", b.get("perplexity", 30)), name="perplexity"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "tsne_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_umap_2d": lambda p, b: _umap_2d(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            parse_int(p.get("n_neighbors", b.get("n_neighbors", 15)), name="n_neighbors"),
            parse_float(p.get("min_dist", b.get("min_dist", 0.1)), name="min_dist"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "umap_2d")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_scree": lambda p, b: _scree(
            p.get("X_path", b.get("X_path", "")),
            parse_int(p.get("n_components", b.get("n_components", 20)), name="n_components"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "pca_scree")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
        "/viz_reduction_grid": lambda p, b: _reduction_grid(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("labels_json", b.get("labels_json", "")),
            _parse_seq(p.get("methods", b.get("methods", "pca,kernel_pca,isomap,mds,tsne,umap")),
                       ("pca", "kernel_pca", "isomap", "mds", "tsne", "umap")),
            parse_int(p.get("perplexity", b.get("perplexity", 30)), name="perplexity"),
            parse_int(p.get("n_neighbors", b.get("n_neighbors", 15)), name="n_neighbors"),
            parse_float(p.get("min_dist", b.get("min_dist", 0.1)), name="min_dist"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", D)),
            p.get("name", b.get("name", "reduction_grid")),
            _parse_seq(p.get("formats", b.get("formats", F)), DEFAULT_FORMATS),
        ),
    }


# ============================================================================
#  Standalone entry (python server.py [--http])
# ============================================================================

if __name__ == "__main__":
    from utils.env import skill_bootstrap
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    from utils.http_server import SkillServer
    SkillServer(register, http_routes,
                mcp_name="dim-reduction-viz", default_port=8761).run()
