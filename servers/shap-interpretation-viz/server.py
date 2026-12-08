"""shap-interpretation-viz skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — initialise the plotting module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Input contract (file-based): a *fitted* model (joblib) + data CSVs in,
a **list** of figure paths back (multi-class → one figure per class).
    model_path   — joblib dump of a fitted sklearn estimator
    X_path, y_path — CSV files (y = first column)
    task_type     — "regression" | "classification"
    max_display   — max features shown
    sample_index  — (waterfall only) which row to explain
    out_dir, name — figure output location / filename stem

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

from pathlib import Path

from utils.env import env_getter
from utils.params import parse_bool, parse_int
from utils.data import read_table, load_target_series, load_model, resolve_y
from utils.state import ensure_built
from utils.plot import load_local_plotting, DEFAULT_FIGURE_DIR

_plot = None
_ready = False


# ============================================================================
#  Plugin exports (called by gateway or standalone)
# ============================================================================

def build(skill_dir: Path, env: dict[str, str] | None = None) -> None:
    """Initialise the SHAP interpretability plotting module."""
    global _plot
    _env = env_getter(env)
    _plot = load_local_plotting(skill_dir)


def _check():
    ensure_built(_plot, "shap-interpretation-viz")


# ============================================================================
#  Shared business logic
# ============================================================================

def _shap(kind, model_path, X_path, y_path, separate_y, y_col, task_type, max_display, sample_index, out_dir, name):
    _check()
    model = load_model(model_path)
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    if kind == "waterfall":
        return _plot[kind](model, X, y, task_type, max_display, sample_index, out_dir, name)
    return _plot[kind](model, X, y, task_type, max_display, out_dir, name)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def viz_shap_bar(model_path: str, X_path: str, y_path: str = "", task_type: str = "classification",
                    separate_y: bool = True, y_col: str = "",
                    max_display: int = 15,
                    out_dir: str = DEFAULT_FIGURE_DIR, name: str = "bar") -> dict:
        """SHAP bar plot of mean |SHAP| per feature (one figure per class).

        - separate_y=true (default): y from separate `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path`.
        """
        return {"figures": _shap("bar", model_path, X_path, y_path, separate_y, y_col, task_type,
                                 max_display, 0, out_dir, name)}

    @mcp.tool()
    def viz_shap_beeswarm(model_path: str, X_path: str, y_path: str = "", task_type: str = "classification",
                          separate_y: bool = True, y_col: str = "",
                          max_display: int = 15,
                          out_dir: str = DEFAULT_FIGURE_DIR, name: str = "beeswarm") -> dict:
        """SHAP beeswarm plot of feature value vs. SHAP contribution.

        - separate_y=true (default): y from separate `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path`.
        """
        return {"figures": _shap("beeswarm", model_path, X_path, y_path, separate_y, y_col, task_type,
                                 max_display, 0, out_dir, name)}

    @mcp.tool()
    def viz_shap_heatmap(model_path: str, X_path: str, y_path: str = "", task_type: str = "classification",
                         separate_y: bool = True, y_col: str = "",
                         max_display: int = 15,
                         out_dir: str = DEFAULT_FIGURE_DIR, name: str = "heatmap") -> dict:
        """SHAP heatmap of SHAP values across samples/features.

        - separate_y=true (default): y from separate `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path`.
        """
        return {"figures": _shap("heatmap", model_path, X_path, y_path, separate_y, y_col, task_type,
                                 max_display, 0, out_dir, name)}

    @mcp.tool()
    def viz_shap_waterfall(model_path: str, X_path: str, y_path: str = "", task_type: str = "classification",
                           separate_y: bool = True, y_col: str = "",
                           max_display: int = 15, sample_index: int = 0,
                           out_dir: str = DEFAULT_FIGURE_DIR, name: str = "waterfall") -> dict:
        """SHAP waterfall plot explaining a single prediction (sample_index).

        - separate_y=true (default): y from separate `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path`.
        """
        return {"figures": _shap("waterfall", model_path, X_path, y_path, separate_y, y_col, task_type,
                                 max_display, sample_index, out_dir, name)}


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()
    return {
        "/viz_shap_bar": lambda p, b: {"figures": _shap(
            "bar", p.get("model_path", b.get("model_path", "")),
            p.get("X_path", b.get("X_path", "")), p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("max_display", b.get("max_display", 15)), name="max_display"),
            0, p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "bar")))},
        "/viz_shap_beeswarm": lambda p, b: {"figures": _shap(
            "beeswarm", p.get("model_path", b.get("model_path", "")),
            p.get("X_path", b.get("X_path", "")), p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("max_display", b.get("max_display", 15)), name="max_display"),
            0, p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "beeswarm")))},
        "/viz_shap_heatmap": lambda p, b: {"figures": _shap(
            "heatmap", p.get("model_path", b.get("model_path", "")),
            p.get("X_path", b.get("X_path", "")), p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("max_display", b.get("max_display", 15)), name="max_display"),
            0, p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "heatmap")))},
        "/viz_shap_waterfall": lambda p, b: {"figures": _shap(
            "waterfall", p.get("model_path", b.get("model_path", "")),
            p.get("X_path", b.get("X_path", "")), p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "classification")),
            parse_int(p.get("max_display", b.get("max_display", 15)), name="max_display"),
            parse_int(p.get("sample_index", b.get("sample_index", 0)), name="sample_index"),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "waterfall")))},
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
                mcp_name="shap-interpretation-viz", default_port=8761).run()
