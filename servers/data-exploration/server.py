"""data-exploration skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — initialise the plotting module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Input contract (file-based): CSV paths for data, figure paths returned.
    target_path / X_path / y_path  — CSV files (y = first column)
    task_type                       — "classification" | "regression"
    out_dir, name                   — figure output location / filename stem
    formats                         — "png" | "png,pdf,svg" (vector for papers)

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

from pathlib import Path
import importlib.util as _ilu
import json

from utils.env import env_getter
from utils.params import parse_bool, parse_int
from utils.data import read_table, load_target_series, resolve_y, require_numeric_columns
from utils.state import ensure_built
from utils.plot import load_local_plotting, DEFAULT_FIGURE_DIR

_plot = None
_profiler = None
_core = None
_ready = False


# ============================================================================
#  Plugin exports (called by gateway or standalone)
# ============================================================================

def build(skill_dir: Path, env: dict[str, str] | None = None) -> None:
    """Initialise the plotting module, profiling core, and profiler."""
    global _plot, _profiler, _core
    _env = env_getter(env)
    _plot = load_local_plotting(skill_dir)
    _core = _load_core(skill_dir)
    _profiler = _core.DataProfiler()


def _check():
    ensure_built(_plot, "data-exploration")
    ensure_built(_profiler, "data-exploration")


def _parse_formats(value, default=("png",)) -> tuple:
    """Parse formats into a tuple of lower-cased format strings.

    Accepts a comma-separated string (from HTTP/MCP params) or a list/tuple of
    format names (e.g. the function's own tuple default). Returns ``default``
    when ``value`` is empty/None.
    """
    if value is None or value == "":
        return tuple(default)
    if isinstance(value, (list, tuple)):
        return tuple(str(p).strip().lower() for p in value if str(p).strip())
    return tuple(p.strip().lower() for p in str(value).split(",") if p.strip())


def _load_core(skill_dir: Path):
    """Load core.py under a UNIQUE sys.modules name (avoids collision)."""
    sd = Path(skill_dir).resolve()
    spec = _ilu.spec_from_file_location(
        f"core_{sd.name.replace('-', '_')}", str(sd / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_json_or_csv(raw):
    """Parse a JSON list / dict; fall back to comma-separated strings."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (list, dict)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return [x.strip() for x in raw.split(",") if x.strip()]
    return raw


def _profile_types(data_path: str, out_dir: str | None = None, columns=None,
                   max_string_values: int = 50, plot: bool = False,
                   formats: tuple = ("png", "pdf", "svg")) -> dict:
    """Per-column feature data-type statistics: classify each column as numeric
    / string / mixed / empty, reporting the string value distribution per
    column. Optionally render a per-column type-consistency bar chart. Never
    modifies the data.
    """
    _check()
    report = _profiler.profile_types(
        data_path=data_path, columns=columns, out_dir=out_dir,
        max_string_values=max_string_values)
    if plot and out_dir:
        fig = _plot["type_bar"](
            data_path, out_dir,
            _parse_formats(formats, ("png", "pdf", "svg")))
        if fig:
            report["figure"] = {"name": "type_bar", "paths": fig}
    return report


def _preview_table(data_path: str, n_preview: int = 5) -> dict:
    """Lightweight first-look at a dataset (columns, row count, sample rows)."""
    _check()
    return _profiler.preview_table(data_path=data_path, n_preview=n_preview)


# ============================================================================
#  Shared business logic
# ============================================================================

def _balance_ratio(target_path: str, separate_y: bool, y_col: str,
                   task_type: str, out_dir: str, name: str,
                   x_scale: str = "linear", y_scale: str = "linear",
                   cdf: bool = False, title: str = "", xlabel: str = "Value",
                   color: str = "#4472C4") -> dict:
    _check()
    if x_scale not in ("linear", "log"):
        raise ValueError(f"x_scale must be 'linear' or 'log', got '{x_scale}'")
    if y_scale not in ("linear", "log"):
        raise ValueError(f"y_scale must be 'linear' or 'log', got '{y_scale}'")
    if separate_y:
        s = load_target_series(target_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        s = read_table(target_path)[y_col]
    return _plot["balance_ratio"](s, task_type, out_dir, name,
                                  x_scale=x_scale, y_scale=y_scale, cdf=cdf,
                                  title=title, xlabel=xlabel, color=color)


def _feature_importance(X_path: str, y_path: str, separate_y: bool, y_col: str,
                        task_type: str, top_n: int, random_state: int,
                        out_dir: str, name: str,
                        title: str = "", formats: tuple = ("png",)) -> dict:
    _check()
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["feature_importance"](X, y, task_type, top_n, random_state, out_dir, name,
                                        title=title, formats=formats)


def _feature_importance_subtasks(data_path: str, feature_cols: list,
                                  subtask_glob: str, task_type: str,
                                  top_n: int, random_state: int,
                                  exclude_zero_target: bool, aggregate: str,
                                  out_dir: str, name: str,
                                  title: str = "", formats: tuple = ("png",)) -> dict:
    _check()
    data = read_table(data_path)
    if isinstance(feature_cols, str):
        feature_cols = [c.strip() for c in feature_cols.split(",") if c.strip()]
    return _plot["feature_importance_subtasks"](
        data, feature_cols, subtask_glob, task_type, top_n, random_state,
        exclude_zero_target, aggregate, out_dir, name, title=title, formats=formats)


def _correlation(X_path: str, out_dir: str, name: str, method: str,
                 formats: tuple) -> dict:
    _check()
    X = read_table(X_path)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["correlation"](X, out_dir, name, method, formats)


def _distribution_grid(X_path: str, out_dir: str, name: str, kind: str,
                       max_features: int, formats: tuple) -> dict:
    _check()
    X = read_table(X_path)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["distribution_grid"](X, out_dir, name, kind, max_features, formats)


def _grouped_box(X_path: str, y_path: str, separate_y: bool, y_col: str,
                 task_type: str, top_n: int, kind: str, out_dir: str,
                 name: str, formats: tuple) -> dict:
    _check()
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["grouped_box"](X, y, out_dir, name, top_n, kind, formats)


def _regression_scatter(X_path: str, y_path: str, separate_y: bool, y_col: str,
                        top_n: int, out_dir: str, name: str, formats: tuple) -> dict:
    _check()
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["regression_scatter"](X, y, out_dir, name, top_n, formats)


def _normality_tests(X_path: str, out_dir: str, name: str,
                     max_features: int, formats: tuple) -> dict:
    _check()
    X = read_table(X_path)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["normality_tests"](X, out_dir, name, max_features, formats)


def _group_difference_tests(X_path: str, y_path: str, separate_y: bool, y_col: str,
                            method: str, out_dir: str, name: str,
                            formats: tuple) -> dict:
    _check()
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["group_difference_tests"](X, y, out_dir, name, method, formats)


def _missingness_matrix(data_path: str, columns=None, out_dir: str | None = None,
                         compute_predictability: bool = True) -> dict:
    """Build the missing-value indicator matrix and (optionally) the per-column
    missingness-predictability (shadow-matrix) AUC. The table is never modified.
    """
    _check()
    return _profiler.missingness_matrix(
        data_path=data_path, columns=columns, out_dir=out_dir,
        compute_predictability=compute_predictability)


def _littles_mcar(data_path: str, numeric_only: bool = True) -> dict:
    """Little's MCAR test over the numeric columns with partial missingness."""
    _check()
    return _profiler.littles_mcar(data_path=data_path, numeric_only=numeric_only)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def profile_types(data_path: str, out_dir: str = "", columns: str = "",
                      max_string_values: int = 50, plot: bool = False,
                      formats: str = "png,pdf,svg") -> dict:
        """Per-column feature data-type statistics: classify each column as
        numeric / string / mixed / empty and report the string value
        distribution, so the agent can interpret each feature's typing. Set
    plot=True (with out_dir) to also render a per-column type-consistency
    bar chart (string-cell rate per column). The table is never modified.
    For a cheap
        first-look (columns, row count, sample rows) on a large file, use
        ``preview_table`` instead.
        """
        cols = _parse_json_or_csv(columns) if columns else None
        return _profile_types(
            data_path, out_dir or None, cols, max_string_values,
            parse_bool(plot, False),
            _parse_formats(formats, ("png", "pdf", "svg")))

    @mcp.tool()
    def preview_table(data_path: str, n_preview: int = 5) -> dict:
        """Lightweight first-look at a dataset: list its columns, count its
        rows, and return a few sample rows — without loading the whole file.
        Scales to 1 GB+ CSV / CSV.GZ / Excel files (the row count is a
        streaming tally, only the header + first ``n_preview`` rows are read).
        Use this to decide whether a deeper ``profile_types`` scan is needed.
        The table is never modified.
        """
        return _preview_table(data_path, n_preview)

    @mcp.tool()
    def viz_balance_ratio(target_path: str, task_type: str,
                          separate_y: bool = True, y_col: str = "",
                          out_dir: str = DEFAULT_FIGURE_DIR,
                          name: str = "balance_ratio",
                          x_scale: str = "linear", y_scale: str = "linear",
                          cdf: bool = False, title: str = "",
                          xlabel: str = "Value", color: str = "#4472C4") -> dict:
        """Plot target balance (classification) or value distribution (regression).

        - separate_y=true (default): target is the first column of `target_path`.
        - separate_y=false: target column `y_col` is read from `target_path` (same file).
        - regression branch only: `x_scale`/`y_scale`="log" apply axis transforms;
          `cdf`=true plots the empirical cumulative distribution instead of a hist.
          For polished output, `title`, `xlabel`, and `color` (hex) override defaults.
        """
        return _balance_ratio(target_path, separate_y, y_col, task_type, out_dir,
                              name, x_scale, y_scale, cdf, title, xlabel, color)

    @mcp.tool()
    def viz_feature_importance(X_path: str, y_path: str = "", task_type: str = "classification",
                               separate_y: bool = True, y_col: str = "",
                               top_n: int = 10, random_state: int = 1412,
                               out_dir: str = DEFAULT_FIGURE_DIR,
                               name: str = "feature_importance",
                               title: str = "", formats: str = "png") -> dict:
        """Plot top-N feature importance via mutual information.

        - separate_y=true (default): y comes from separate file `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path` (auto row-aligned,
          and automatically excluded from X to avoid leakage).
        - `title` overrides the default auto-generated title (long titles are
          auto-wrapped to prevent truncation).
        """
        return _feature_importance(X_path, y_path, separate_y, y_col, task_type,
                                   top_n, random_state, out_dir, name,
                                   title=title, formats=_parse_formats(formats))

    @mcp.tool()
    def viz_feature_importance_subtasks(data_path: str, feature_cols: str,
                                         subtask_glob: str,
                                         task_type: str = "classification",
                                         top_n: int = 10, random_state: int = 1412,
                                         exclude_zero_target: bool = False,
                                         aggregate: str = "mean",
                                         out_dir: str = DEFAULT_FIGURE_DIR,
                                         name: str = "feature_importance_subtasks",
                                         title: str = "",
                                         formats: str = "png,pdf,svg") -> dict:
        """Per-subtask feature importance via mutual information.

        For datasets organised as many parallel subtasks sharing ONE feature set
        but each with its own target column (e.g. ProtCrown's 178 proteins: each a
        binary classification via `type_*` columns or an RPA regression via
        `rpa_*` columns, over the same samples).
        - `data_path`: wide CSV containing `feature_cols` AND the subtask target
          columns.
        - `feature_cols`: comma-separated explicit feature column names (never
          treated as subtask targets -> no leakage).
        - `subtask_glob`: fnmatch glob over the subtask target columns
          (e.g. "type_*" or "rpa_*").
        - `exclude_zero_target`: for regression with zero-inflated targets (RPA),
          drop rows where the subtask target == 0 before computing MI.
        - `aggregate`: "mean" | "median" across the per-subtask MI vectors.
        Returns the top-N bar chart (aggregated MI +/-1 SD across subtasks) plus a
        CSV of the full per-subtask MI matrix.
        """
        return _feature_importance_subtasks(
            data_path, feature_cols, subtask_glob, task_type, top_n, random_state,
            exclude_zero_target, aggregate, out_dir, name, title=title,
            formats=_parse_formats(formats))

    @mcp.tool()
    def viz_correlation(X_path: str, out_dir: str = DEFAULT_FIGURE_DIR,
                        name: str = "correlation", method: str = "pearson",
                        formats: str = "png") -> dict:
        """Plot a masked correlation heatmap of the numeric features.

        `method`: pearson | spearman | kendall. `formats`: comma list,
        e.g. "png,pdf,svg" for publication-ready vector output.
        """
        return _correlation(X_path, out_dir, name, method, _parse_formats(formats))

    @mcp.tool()
    def viz_distribution_grid(X_path: str, out_dir: str = DEFAULT_FIGURE_DIR,
                              name: str = "dist_grid", kind: str = "hist",
                              max_features: int = 20,
                              formats: str = "png,pdf,svg") -> dict:
        """Small-multiple distribution grid (hist | box | violin) per feature.

        `max_features` caps how many columns are plotted (first N).
        """
        return _distribution_grid(X_path, out_dir, name, kind, max_features,
                                  _parse_formats(formats))

    @mcp.tool()
    def viz_grouped_box(X_path: str, y_path: str = "", task_type: str = "classification",
                        separate_y: bool = True, y_col: str = "",
                        top_n: int = 6, kind: str = "box",
                        out_dir: str = DEFAULT_FIGURE_DIR, name: str = "grouped_box",
                        formats: str = "png,pdf,svg") -> dict:
        """Classification: top-N features by MI, box/violin distribution per class."""
        return _grouped_box(X_path, y_path, separate_y, y_col, task_type, top_n,
                            kind, out_dir, name, _parse_formats(formats))

    @mcp.tool()
    def viz_regression_scatter(X_path: str, y_path: str = "",
                               separate_y: bool = True, y_col: str = "",
                               top_n: int = 6, out_dir: str = DEFAULT_FIGURE_DIR,
                               name: str = "reg_scatter",
                               formats: str = "png,pdf,svg") -> dict:
        """Regression: top-N features by MI, scatter + OLS fit with 95% CI."""
        return _regression_scatter(X_path, y_path, separate_y, y_col, top_n,
                                   out_dir, name, _parse_formats(formats))

    @mcp.tool()
    def viz_normality_tests(X_path: str, out_dir: str = DEFAULT_FIGURE_DIR,
                            name: str = "normality", max_features: int = 20,
                            formats: str = "png,pdf,svg") -> dict:
        """Per-feature normality test (Shapiro-Wilk / D'Agostino) + Q-Q grid.

        Returns a Q-Q figure plus a CSV of (test, statistic, p, normal@0.05).
        """
        return _normality_tests(X_path, out_dir, name, max_features,
                                _parse_formats(formats))

    @mcp.tool()
    def viz_group_difference_tests(X_path: str, y_path: str = "",
                                   separate_y: bool = True, y_col: str = "",
                                   method: str = "auto",
                                   out_dir: str = DEFAULT_FIGURE_DIR,
                                   name: str = "group_diff",
                                   formats: str = "png,pdf,svg") -> dict:
        """Classification: per-feature group-difference test (ANOVA / Kruskal).

        `method`: auto (picks by normality + variance homogeneity) | anova |
        kruskal. Returns a -log10(p) bar chart plus a CSV with significance stars.
        """
        return _group_difference_tests(X_path, y_path, separate_y, y_col, method,
                                       out_dir, name, _parse_formats(formats))

    @mcp.tool(name="missingness_matrix")
    def _t_missingness_matrix(data_path: str, out_dir: str = "",
                               columns: str = "",
                               compute_predictability: bool = True) -> dict:
        """Build the missing-value indicator matrix and diagnose whether
        missingness is predictable from other features.

        `data_path`: a table (`.csv` / `.csv.gz` / `.xlsx` / `.xls`). `columns`:
        optional JSON list / CSV of column names to restrict to. `out_dir`: when
        set, writes `missing_matrix.csv` (0/1 indicator matrix) and, when
        `compute_predictability=true`, `missingness_predictability.csv`. With
        `compute_predictability=true` (default) every partially-missing column is
        scored by a logistic model that predicts its missingness from the other
        numeric columns — the AUC (shadow-matrix signal) says whether
        missingness is nearly random (≈0.5) or systematic (>0.7). The table is
        never modified.
        """
        cols = _parse_json_or_csv(columns) if columns else None
        return _missingness_matrix(
            data_path, cols, out_dir or None,
            parse_bool(compute_predictability, True))

    @mcp.tool(name="littles_mcar")
    def _t_littles_mcar(data_path: str, numeric_only: bool = True) -> dict:
        """Little's MCAR test (Little, 1988) for the numeric columns.

        Tests H0: data are Missing Completely At Random vs H1: not MCAR
        (MAR/MNAR). Uses only numeric columns with *partial* missingness
        (some observed, some missing); fully-observed / fully-missing columns
        are excluded. Returns `chi2_statistic`, `df`, `p_value`, `significant`,
        `interpretation`, plus a per-variable t-test addendum
        (`per_variable_tests`). A small `p_value` (<0.05) rejects MCAR. The
        table is never modified.
        """
        return _littles_mcar(data_path, parse_bool(numeric_only, True))


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()
    return {
        "/profile_types": lambda p, b: _profile_types(
            p.get("data_path", b.get("data_path", "")),
            p.get("out_dir", b.get("out_dir")) or None,
            _parse_json_or_csv(p.get("columns", b.get("columns"))),
            parse_int(p.get("max_string_values", b.get("max_string_values", 50)), name="max_string_values"),
            parse_bool(p.get("plot", b.get("plot", False)), False),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg")), ("png", "pdf", "svg")),
        ),
        "/preview_table": lambda p, b: _preview_table(
            p.get("data_path", b.get("data_path", "")),
            parse_int(p.get("n_preview", b.get("n_preview", 5)), name="n_preview"),
        ),
        "/viz_balance_ratio": lambda p, b: _balance_ratio(
            p.get("target_path", b.get("target_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "balance_ratio")),
            p.get("x_scale", b.get("x_scale", "linear")),
            p.get("y_scale", b.get("y_scale", "linear")),
            parse_bool(p.get("cdf", b.get("cdf", False)), False),
            p.get("title", b.get("title", "")),
            p.get("xlabel", b.get("xlabel", "Value")),
            p.get("color", b.get("color", "#4472C4")),
        ),
        "/viz_feature_importance": lambda p, b: _feature_importance(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("top_n", b.get("top_n", 10)), name="top_n"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "feature_importance")),
            p.get("title", b.get("title", "")),
            _parse_formats(p.get("formats", b.get("formats", "png"))),
        ),
        "/viz_feature_importance_subtasks": lambda p, b: _feature_importance_subtasks(
            p.get("data_path", b.get("data_path", "")),
            p.get("feature_cols", b.get("feature_cols", "")),
            p.get("subtask_glob", b.get("subtask_glob", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("top_n", b.get("top_n", 10)), name="top_n"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            parse_bool(p.get("exclude_zero_target", b.get("exclude_zero_target", False)), False),
            p.get("aggregate", b.get("aggregate", "mean")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "feature_importance_subtasks")),
            p.get("title", b.get("title", "")),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/viz_correlation": lambda p, b: _correlation(
            p.get("X_path", b.get("X_path", "")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "correlation")),
            p.get("method", b.get("method", "pearson")),
            _parse_formats(p.get("formats", b.get("formats", "png"))),
        ),
        "/viz_distribution_grid": lambda p, b: _distribution_grid(
            p.get("X_path", b.get("X_path", "")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "dist_grid")),
            p.get("kind", b.get("kind", "hist")),
            parse_int(p.get("max_features", b.get("max_features", 20)), name="max_features"),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/viz_grouped_box": lambda p, b: _grouped_box(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("top_n", b.get("top_n", 6)), name="top_n"),
            p.get("kind", b.get("kind", "box")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "grouped_box")),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/viz_regression_scatter": lambda p, b: _regression_scatter(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            parse_int(p.get("top_n", b.get("top_n", 6)), name="top_n"),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "reg_scatter")),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/viz_normality_tests": lambda p, b: _normality_tests(
            p.get("X_path", b.get("X_path", "")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "normality")),
            parse_int(p.get("max_features", b.get("max_features", 20)), name="max_features"),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/viz_group_difference_tests": lambda p, b: _group_difference_tests(
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("method", b.get("method", "auto")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "group_diff")),
            _parse_formats(p.get("formats", b.get("formats", "png,pdf,svg"))),
        ),
        "/missingness_matrix": lambda p, b: _missingness_matrix(
            p.get("data_path", b.get("data_path", "")),
            _parse_json_or_csv(p.get("columns", b.get("columns"))),
            p.get("out_dir", b.get("out_dir")) or None,
            parse_bool(p.get("compute_predictability",
                              b.get("compute_predictability", True)), True),
        ),
        "/littles_mcar": lambda p, b: _littles_mcar(
            p.get("data_path", b.get("data_path", "")),
            parse_bool(p.get("numeric_only", b.get("numeric_only", True)), True),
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
                mcp_name="data-exploration", default_port=8761).run()
