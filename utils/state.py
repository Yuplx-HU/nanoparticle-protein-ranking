"""Built-state guard shared by every skill server.

Every server follows the contract: the gateway calls ``build()`` first, then
``register()`` / ``http_routes()``. Business functions call
``ensure_built(_state, NAME)`` to fail fast with a clear message if used before
``build()``.
"""

from __future__ import annotations


def ensure_built(state, skill_name: str) -> None:
    """Raise ``RuntimeError`` if the skill has not been built yet.

    ``state`` is the module-level object populated by ``build()`` (typically
    ``None`` before build, a real object / dict afterwards).
    """
    if state is None:
        raise RuntimeError(f"{skill_name} not built — call build() first")
