"""traditional-ml-trainer skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — load the training pipeline module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Consumes a *preprocessed* local training task (already imputed + feature
engineered + train/test-split by upstream skills) and trains a selection of
classical ML models with built-in hyperparameter search. The agent only picks
the models and the HPO strategy (``search_strategy``) — the search spaces are
internal (see model_parameters.py); ``grid`` is the exhaustive cheap baseline and
``halving``/``bayes``/``optuna`` are heuristic comparison strategies.

Endpoints:
    /train_models    train the requested models on a task dir
    /list_targets    list all tasks under a tasks root
    /check_results   read the training summary for a trained task
    /save_best_model promote a chosen model into best/model.joblib

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

import importlib.util as _ilu
import json
from pathlib import Path

from utils.env import env_getter
from utils.state import ensure_built

_core = None


# ── Collision-safe loader for the local core module ──
# Same pattern as utils/plot.load_local_plotting: load core.py under a unique
# module name so it does not clobber another server's module in the gateway.
def _load_core(skill_dir: Path):
    skill_dir = Path(skill_dir)
    unique = f"core_{skill_dir.name.replace('-', '_')}"
    spec = _ilu.spec_from_file_location(unique, str(skill_dir / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
#  Plugin exports (called by gateway or standalone)
# ============================================================================

def build(skill_dir: Path, env: dict[str, str] | None = None) -> None:
    """Load the training pipeline (and, transitively, model_parameters)."""
    global _core
    _env = env_getter(env)
    _core = _load_core(skill_dir)


def _check():
    ensure_built(_core, "traditional-ml-trainer")


# ============================================================================
#  Shared business logic
# ============================================================================

def _train(task_dir, out_dir, model_names, average_method, search_strategy="random",
           component_params=None):
    _check()
    if isinstance(component_params, str):
        # HTTP transports a dict as a JSON string; MCP passes a real dict.
        component_params = json.loads(component_params) if component_params.strip() else None
    return _core.train_task(
        task_dir=task_dir,
        out_dir=out_dir,
        model_names=model_names,
        average_method=average_method,
        search_strategy=search_strategy,
        component_params=component_params,
        save=True,
    )


def _list(tasks_root):
    _check()
    return _core.list_tasks(tasks_root)


def _check_res(out_dir, task_name):
    _check()
    return _core.check_results(out_dir, task_name)


def _save_best(out_dir, task_name, model_name, dest):
    _check()
    return _core.save_best_model(out_dir, task_name, model_name, dest)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def train_models(task_dir: str, out_dir: str = "output/models",
                     model_names: str = "all", average_method: str = "macro",
                     search_strategy: str = "random",
                     component_params: dict | None = None) -> dict:
        """Train classical ML models on a preprocessed local training task.

        - task_dir: dir with task.json + X_train/X_test/y_train/y_test.csv
          (already imputed + feature-engineered + split by upstream skills).
        - model_names: comma-separated subset of rf,ert,svm,gbdt,xgb,lgb,vote,
          stack, or "all" (default).
        - average_method: classification averaging for best-model selection.
        - search_strategy: HPO strategy — "grid" (exhaustive cheap baseline) or
          "random"/"halving"/"bayes"/"optuna" (heuristics). Default "random".
        - component_params: optional {base_model: params} mapping used to build
          ``vote`` or ``stack`` over already-tuned bases. Ignored by every other
          model.
        A task dir may also ship an optional ``groups_train.csv`` (one group label
        per X_train row); when present the inner HPO CV keeps each group inside a
        single fold. Absent -> legacy group-blind behaviour.
        Returns a summary with per-model metrics and the best model.
        """
        return _train(task_dir, out_dir, model_names, average_method, search_strategy,
                      component_params)

    @mcp.tool()
    def list_targets(tasks_root: str) -> list:
        """List every training task under tasks_root that has a task.json."""
        return _list(tasks_root)

    @mcp.tool()
    def check_results(out_dir: str, task_name: str) -> dict:
        """Read the training summary (metrics, best model) for a trained task."""
        return _check_res(out_dir, task_name)

    @mcp.tool()
    def save_best_model(out_dir: str, task_name: str, model_name: str = "",
                        dest: str = "") -> dict:
        """Promote a chosen model into best/model.joblib (default: auto-best)."""
        return _save_best(out_dir, task_name, model_name or None, dest or None)


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()
    return {
        "/train_models": lambda p, b: _train(
            p.get("task_dir", b.get("task_dir", "")),
            p.get("out_dir", b.get("out_dir", "output/models")),
            p.get("model_names", b.get("model_names", "all")),
            p.get("average_method", b.get("average_method", "macro")),
            p.get("search_strategy", b.get("search_strategy", "random")),
            p.get("component_params", b.get("component_params")),
        ),
        "/list_targets": lambda p, b: _list(
            p.get("tasks_root", b.get("tasks_root", "")),
        ),
        "/check_results": lambda p, b: _check_res(
            p.get("out_dir", b.get("out_dir", "output/models")),
            p.get("task_name", b.get("task_name", "")),
        ),
        "/save_best_model": lambda p, b: _save_best(
            p.get("out_dir", b.get("out_dir", "output/models")),
            p.get("task_name", b.get("task_name", "")),
            p.get("model_name", b.get("model_name", "")) or None,
            p.get("dest", b.get("dest", "")) or None,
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
                mcp_name="traditional-ml-trainer", default_port=8761).run()
