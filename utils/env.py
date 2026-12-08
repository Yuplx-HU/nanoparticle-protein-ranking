"""Skill bootstrap — path setup, environment loading, and env helpers.

Usage in any skill's server.py / cli.py:

    from utils.env import skill_bootstrap, load_env_file, env_getter

    SKILL_DIR, ROOT = skill_bootstrap(__file__)
    db_url = require_env("POSTGRESQL_URL")

    # Or with per-skill env override (for gateway use):
    get_env = env_getter({"POSTGRESQL_URL": "..."})
    db_url = get_env("POSTGRESQL_URL")
"""

import os
import sys
from pathlib import Path


# Module-level cache: skill dir of the first caller (set by skill_bootstrap).
_caller_skill_dir: Path | None = None


# ═══════════════════════════════════════════════════════
#  Path bootstrapping
# ═══════════════════════════════════════════════════════

def skill_bootstrap(caller_file: str) -> tuple[Path, Path]:
    """Bootstrap a skill: add paths, load .env, return (skill_dir, root_dir).

    Call this once at the top of any skill entry point (server.py or cli.py):

        SKILL_DIR, ROOT = skill_bootstrap(__file__)

    Args:
        caller_file: Pass ``__file__`` from the calling module.

    Returns:
        (skill_dir, root_dir) as Path objects.
    """
    global _caller_skill_dir

    skill_dir = Path(caller_file).resolve().parent
    root = skill_dir.parent.parent
    _caller_skill_dir = skill_dir

    # Ensure project root and skill dir are importable
    for p in [str(root), str(skill_dir)]:
        if p not in sys.path:
            sys.path.insert(0, p)

    # Load skill-level .env (dev convenience; MCP config env takes precedence)
    load_env_file(skill_dir / ".env")

    return skill_dir, root


# ═══════════════════════════════════════════════════════
#  Environment loading
# ═══════════════════════════════════════════════════════

def load_env_file(env_path: Path) -> dict[str, str] | None:
    """Parse a .env file and load it into ``os.environ`` (override=True).

    Returns the parsed key-value dict, or None if the file doesn't exist.
    Call this **before** any module that reads ``os.getenv()`` at import time.

        env = load_env_file(Path("servers/my-skill/.env"))
    """
    env_path = Path(env_path)
    if not env_path.exists():
        return None

    # Write into os.environ so config modules that read at import time work
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=True)
    except ImportError:
        pass

    # Also return a clean dict (for explicit passing to build())
    env: dict[str, str] = {}
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


# ═══════════════════════════════════════════════════════
#  Env access helpers
# ═══════════════════════════════════════════════════════

def env_getter(overrides: dict[str, str] | None = None):
    """Return a callable that merges a dict with ``os.environ``.

    Usage in tools.py ``build()``:

        _env = env_getter(env)  # env from gateway; None = os.environ only
        url = _env("POSTGRESQL_URL")

    When an override dict is provided, it takes precedence over os.environ.
    """
    if overrides:
        return lambda key, default=None: overrides.get(key) or os.environ.get(key, default)
    return os.environ.get


def require_env(name: str) -> str:
    """Get a required environment variable, raising if unset.

    The error message includes the skill's .env path for user guidance.

        db_url = require_env("POSTGRESQL_URL")
    """
    val = os.getenv(name)
    if not val:
        env_hint = f"servers/{_caller_skill_dir.name}/.env" if _caller_skill_dir else ".env"
        raise RuntimeError(
            f"{name} is required but not set. "
            f"Configure it in {env_hint} or your MCP config env block."
        )
    return val
