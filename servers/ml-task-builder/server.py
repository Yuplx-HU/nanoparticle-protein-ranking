"""ml-task-builder skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — load the task-building module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

Consumes a feature dir (ml_features contract) and produces one task_dir per
target (ml_training_task contract) that `traditional-ml-trainer` consumes.

Endpoints:
    /build_tasks   split a feature table into per-target training tasks
    /list_tasks    list built task_dirs under an output root

Standalone usage:
    python server.py                  # MCP mode
    python server.py --http --port=8761  # HTTP mode
"""

import importlib.util as _ilu
from pathlib import Path

from utils.params import parse_float, parse_int
from utils.state import ensure_built

_core = None


# ── Collision-safe loader for the local core module ──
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
    """Load the task-building module."""
    global _core
    _core = _load_core(skill_dir)


def _check():
    ensure_built(_core, "ml-task-builder")


# ============================================================================
#  Shared business logic
# ============================================================================

def _build(feature_dir, output_root, targets, test_size, random_state,
           include_features=None, task_group=None):
    _check()
    return _core.build_tasks(
        feature_dir=feature_dir,
        output_root=output_root,
        targets=targets,
        test_size=test_size,
        random_state=random_state,
        include_features=include_features,
        task_group=task_group,
    )


def _list(output_root):
    _check()
    return _core.list_built_tasks(output_root)


# ============================================================================
#  register() — for FastMCP (called by gateway)
# ============================================================================

def register(mcp) -> None:
    """Register all tools on a FastMCP instance."""
    _check()

    @mcp.tool()
    def build_tasks(feature_dir: str, output_root: str, targets: str = "",
                    test_size: float = None, random_state: int = None,
                    include_features: str = "",
                    task_group: str = "") -> dict:
        """Split a cleaned feature table into per-target training tasks.

        - feature_dir: dir with features.csv (ml_features contract).
        - output_root: where to write task_dirs (ml_training_task contract).
        - targets: target spec as JSON
          ([{"name","column","type","stratify"}]) or a comma-separated string of
          target column names (default type 'regression'). In JSON form `type`
          is required per target; the comma form defaults to 'regression'. This
          is the builder's own input.
        - test_size / random_state: split ratio and seed (default 0.2 / 1412).
        - include_features: comma-separated feature whitelist, or '' for all.
        - task_group: grouping label for output task dirs (default 'ml_tasks').
        Returns a summary with built task_dir paths.
        """
        return _build(feature_dir, output_root, targets or None, test_size,
                      random_state, include_features or None,
                      task_group or None)

    @mcp.tool()
    def list_tasks(output_root: str) -> list:
        """List every built task_dir under output_root that has a task.json."""
        return _list(output_root)


# ============================================================================
#  http_routes() — for HTTP mode
# ============================================================================

def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()

    def _require_output_root(p, b):
        out = p.get("output_root", b.get("output_root"))
        if not out:
            raise ValueError("output_root is required")
        return out

    return {
        "/build_tasks": lambda p, b: _build(
            p.get("feature_dir", b.get("feature_dir", "")),
            _require_output_root(p, b),
            p.get("targets", b.get("targets", "")) or None,
            parse_float(p.get("test_size", b.get("test_size", None)),
                       default=None, name="test_size"),
            parse_int(p.get("random_state", b.get("random_state", None)),
                      default=None, name="random_state"),
            p.get("include_features", b.get("include_features", "")) or None,
            p.get("task_group", b.get("task_group", "")) or None,
        ),
        "/list_tasks": lambda p, b: _list(
            _require_output_root(p, b),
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
                mcp_name="ml-task-builder", default_port=8761).run()
