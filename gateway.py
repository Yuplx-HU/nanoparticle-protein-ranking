"""BioAI Lab Skills Gateway — single-process multi-skill MCP / HTTP server.

Skills are split into two trees:
  skills/<name>/   the portable skill package (SKILL.md + references/ + data),
                   holds BOTH atomic tools and orchestration workflows.
  servers/<name>/  the gateway plugin code (server.py + cli.py + core/plotting),
                   only for skills that expose an HTTP/MCP server.

The gateway auto-discovers ``servers/*/server.py``, calls each
``server.build(skill_dir, env)`` to initialise, then registers all tools
onto one FastMCP instance.

Run as MCP:  python gateway.py
Run as HTTP: python gateway.py --http --port=8761
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import traceback
from pathlib import Path
from typing import Any

from utils.env import load_env_file
from utils.http_server import parse_http_port, run_http, _make_routes_dispatch

# ── Paths ──

ROOT = Path(__file__).resolve().parent
SERVERS_DIR = ROOT / "servers"

# Load root .env first (shared config)
load_env_file(ROOT / ".env")

# ── Discovery ──

def discover_skills() -> list[dict[str, Any]]:
    """Scan ``servers/*/server.py`` and return a list of skill descriptors.

    Only skills with a server.py are loaded here. Pure-orchestration workflow
    skills live under ``skills/<name>/`` and are consumed via their SKILL.md,
    not as gateway plugins.
    """
    skills = []
    if not SERVERS_DIR.is_dir():
        print("[gateway] WARNING: servers/ directory not found")
        return skills
    for candidate in sorted(SERVERS_DIR.iterdir()):
        if not candidate.is_dir():
            continue
        server_py = candidate / "server.py"
        if not server_py.exists():
            continue
        skills.append({
            "name":     candidate.name,
            "dir":      candidate,
            "entry":    server_py,
        })
    if not skills:
        print("[gateway] WARNING: No skills found under servers/*/server.py")
    return skills


def load_skill(skill: dict) -> dict:
    """Import a skill's server module and call build().

    Returns ``{"name": ..., "module": ..., "ok": True}``
            or ``{"name": ..., "ok": False, "error": ...}``
    """
    name = skill["name"]
    skill_dir = skill["dir"]

    # Import server.py via file path (supports kebab-case directory names)
    spec = importlib.util.spec_from_file_location(
        f"{name}_server", str(skill["entry"])
    )
    if spec is None or spec.loader is None:
        return {"name": name, "ok": False, "error": "Failed to create module spec"}
    mod = importlib.util.module_from_spec(spec)

    if str(skill_dir) not in sys.path:
        sys.path.insert(0, str(skill_dir))

    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        return {"name": name, "ok": False, "error": f"Import failed: {e}\n{traceback.format_exc()}"}

    if not (hasattr(mod, "build") and hasattr(mod, "register") and hasattr(mod, "http_routes")):
        return {"name": name, "ok": False, "error": "server.py missing build/register/http_routes"}

    # Load skill-level .env (writes into os.environ for import-time config modules)
    skill_env = load_env_file(skill_dir / ".env")
    try:
        mod.build(skill_dir, env=skill_env)
    except Exception as e:
        return {"name": name, "ok": False, "error": f"build() failed: {e}\n{traceback.format_exc()}"}

    return {"name": name, "module": mod, "ok": True}


# ── Registry builders ──

def build_gateway_mcp():
    """Build a single FastMCP server with all discovered skills registered."""
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("bioai-lab-skills")
    for skill in discover_skills():
        print(f"[gateway] Loading: {skill['name']} ...")
        result = load_skill(skill)
        if not result["ok"]:
            print(f"[gateway]   SKIP {skill['name']}: {result['error']}")
            continue
        try:
            result["module"].register(mcp)
            print(f"[gateway]   OK  {skill['name']}")
        except Exception as e:
            print(f"[gateway]   FAIL {skill['name']}: register() error: {e}")
            traceback.print_exc()
    return mcp


def build_http_routes():
    """Merge all skills' http_routes() into a flat dispatch dict, tracking ownership.

    Returns ``(routes, routes_by_skill)`` where:
      * ``routes``          — ``{path: handler}`` flat dict (passed to the HTTP dispatch).
      * ``routes_by_skill`` — ``{skill_name: [path, ...]}`` for grouped display / debugging.

    A route defined by more than one skill is a *conflict*: the last skill loaded
    wins, and a warning names both skills so the silent override is visible. Skills
    that fail to load are reported (SKIP/FAIL) instead of being silently dropped.
    """
    routes: dict[str, Any] = {}
    routes_by_skill: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for skill in discover_skills():
        result = load_skill(skill)
        if not result["ok"]:
            print(f"[gateway]   SKIP {skill['name']}: {result['error']}")
            continue
        try:
            skill_routes = result["module"].http_routes() or {}
        except Exception as e:
            print(f"[gateway]   FAIL {skill['name']}: http_routes() error: {e}")
            traceback.print_exc()
            continue
        for path, handler in skill_routes.items():
            if path in owner:
                print(f"[gateway] WARN: route conflict {path}: "
                      f"{owner[path]} -> {skill['name']} (latter wins)")
            owner[path] = skill["name"]
            routes[path] = handler
            routes_by_skill.setdefault(skill["name"], []).append(path)
    for name in routes_by_skill:
        routes_by_skill[name].sort()
    return routes, routes_by_skill


def print_routes_banner(routes_by_skill: dict[str, list[str]]) -> None:
    """Print the loaded HTTP routes grouped by skill — far easier to debug.

    Shows, per skill, how many routes it contributed and the route paths, so a
    missing skill (or a route that landed under the wrong skill) is obvious at a
    glance.
    """
    total = sum(len(v) for v in routes_by_skill.values())
    print(f"[gateway] HTTP routes loaded ({total}) across "
          f"{len(routes_by_skill)} skill(s):")
    for skill in sorted(routes_by_skill):
        paths = sorted(routes_by_skill[skill])
        print(f"[gateway]   {skill} ({len(paths)}):")
        print(f"[gateway]     {' '.join(paths)}")


# ── Main ──

if __name__ == "__main__":
    is_http, port = parse_http_port("8761")

    if is_http:
        routes, routes_by_skill = build_http_routes()
        print_routes_banner(routes_by_skill)
        run_http(_make_routes_dispatch(routes), port=port)
    else:
        build_gateway_mcp().run()
