"""model-evaluation-viz skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — initialise the plotting module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Input contract (file-based): a *fitted* model (joblib) + test CSVs in,
figure path back.
    model_path   — joblib dump of a fitted sklearn estimator
    X_path, y_path — CSV files (y = first column)
    task_type     — "regression" | "classification"
    class_names_json — optional JSON list of class label strings
    out_dir, name — figure output location / filename stem

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

import json
from pathlib import Path

from utils.env import env_getter
from utils.params import parse_bool
from utils.data import read_table, load_target_series, load_model, resolve_y, require_numeric_columns
from utils.state import ensure_built
from utils.plot import load_local_plotting, DEFAULT_FIGURE_DIR

_plot = None
_ready = False


# ============================================================================
#  Plugin exports (called by gateway or standalone)
# ============================================================================

def build(skill_dir: Path, env: dict[str, str] | None = None) -> None:
    """Initialise the model-evaluation plotting module."""
    global _plot
    _env = env_getter(env)
    _plot = load_local_plotting(skill_dir)


def _check():
    ensure_built(_plot, "model-evaluation-viz")


# ============================================================================
#  IO helpers
# ============================================================================

def _parse_class_names(class_names_json: str):
    return json.loads(class_names_json) if class_names_json else None


# ============================================================================
#  Shared business logic
# ============================================================================

def _predictions(model_path, X_path, y_path, separate_y, y_col, task_type, class_names_json, out_dir, name):
    _check()
    model = load_model(model_path)
    if separate_y:
        X = read_table(X_path)
        y = load_target_series(y_path)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        X, y = resolve_y(X_path, y_col)
    class_names = _parse_class_names(class_names_json)
    require_numeric_columns(X, ctx="feature matrix")
    return _plot["predictions"](model, X, y, task_type, out_dir, name, class_names)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def viz_predictions(model_path: str, X_path: str, y_path: str = "",
                        task_type: str = "regression", separate_y: bool = True, y_col: str = "",
                        class_names_json: str = "",
                        out_dir: str = DEFAULT_FIGURE_DIR, name: str = "prediction") -> dict:
        """Plot predictions vs. true values (regression) or a confusion matrix (classification).

        - separate_y=true (default): y comes from separate file `y_path`.
        - separate_y=false: y is column `y_col` inside `X_path` (auto row-aligned,
          and automatically excluded from X to avoid leakage).
        """
        return {"figure": _predictions(model_path, X_path, y_path, separate_y, y_col, task_type,
                                        class_names_json, out_dir, name)}


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()
    return {
        "/viz_predictions": lambda p, b: {"figure": _predictions(
            p.get("model_path", b.get("model_path", "")),
            p.get("X_path", b.get("X_path", "")),
            p.get("y_path", b.get("y_path", "")),
            parse_bool(p.get("separate_y", b.get("separate_y", True)), True),
            p.get("y_col", b.get("y_col", "")),
            p.get("task_type", b.get("task_type", "regression")),
            p.get("class_names_json", b.get("class_names_json", "")),
            p.get("out_dir", b.get("out_dir", DEFAULT_FIGURE_DIR)),
            p.get("name", b.get("name", "prediction")),
        )},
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
                mcp_name="model-evaluation-viz", default_port=8761).run()
