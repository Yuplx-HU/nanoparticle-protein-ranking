"""tabpfn-predictor skill — MCP/HTTP standalone or gateway plugin.

Three standard exports (used by gateway):
    build(skill_dir, env)   — load the local core module
    register(mcp)            — register @mcp.tool() functions
    http_routes()            — return {"/path": handler_fn}

The core module sits next to this file and resolves its trained model through
``__file__``, so no absolute paths are needed and the server works from any
working directory.

Standalone usage:
    python server.py                     # MCP mode
    python server.py --http --port=8762  # HTTP mode
"""
from __future__ import annotations

import importlib.util as _ilu
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.params import parse_int  # noqa: E402

_here = Path(__file__).resolve().parent
_core = None


def build(skill_dir: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Load core.py under a unique module name (avoids collisions)."""
    global _core
    spec = _ilu.spec_from_file_location("core_tabpfn_predictor", str(_here / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _core = mod


def _check():
    if _core is None:
        raise RuntimeError("tabpfn-predictor not built; call build() first")


def _predict(input_csv: str, mirror_csv: str = "", truth_csv: str = "",
             out_csv: str = "", batch_cols: str = "paper_doi,sid", limit: int = 10) -> dict:
    _check()
    return _core.predict_pairs(
        input_csv=input_csv, mirror_csv=mirror_csv, truth_csv=truth_csv,
        out_csv=out_csv, batch_cols=batch_cols, limit=limit)


def register(mcp) -> None:
    @mcp.tool()
    def tabpfn_predict(input_csv: str, mirror_csv: str = "", truth_csv: str = "",
                       out_csv: str = "", batch_cols: str = "paper_doi,sid",
                       limit: int = 10) -> dict:
        """Predict binding preference with the trained PC-bond TabPFN model.

        Input is a raw pair table in the PC-bond ``00_raw/pairs.csv`` schema:
        each row is an ordered pair (A, B) with ``first_chain_a/b``,
        ``surface_smiles``, both ``protein_conc_mol_l_a/b``, batch keys
        (``paper_doi``, ``sid``) and ``unit_index_a/b``. The server performs the
        full frozen feature pipeline (descriptor generation -> pair features ->
        construction -> frozen feature set) and scores with the model fitted on
        the 264-row training set. No features or reference set are supplied by
        the caller, and nothing is retrained.

        Optional arguments:
          - ``mirror_csv``: a/b-swapped raw table; derived automatically if absent.
          - ``truth_csv``: table with ``paper_doi``, ``unit_index`` and ``logKb``;
            with batch keys this returns top1 / down1 / Kendall tau-b / Spearman.
          - ``out_csv``: write the scored table (input columns + p [+ p_mirror,
            s, rank]).
          - ``limit``: number of preview rows in the response.
        """
        return _predict(input_csv, mirror_csv, truth_csv, out_csv, batch_cols,
                        parse_int(limit, name="limit"))

    @mcp.tool()
    def tabpfn_model_info() -> dict:
        """Return provenance of the served TabPFN model: training set, features,
        feature-engineering settings and artifact md5s."""
        _check()
        return _core.model_info()


def http_routes() -> dict:
    """Return {path: handler_fn} for HTTP mode."""
    _check()

    def _predict_h(p, b):
        get = lambda k, d="": p.get(k, b.get(k, d))  # noqa: E731
        return _predict(get("input_csv"), get("mirror_csv"), get("truth_csv"),
                        get("out_csv"), get("batch_cols", "paper_doi,sid") or "paper_doi,sid",
                        parse_int(get("limit", 10), name="limit"))

    def _info_h(p, b):
        return _core.model_info()

    return {"/tabpfn_predict": _predict_h, "/tabpfn_model_info": _info_h}


# ============================================================================
#  Standalone entry (python server.py [--http])
# ============================================================================

if __name__ == "__main__":
    from utils.env import skill_bootstrap
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    from utils.http_server import SkillServer
    SkillServer(register, http_routes,
                mcp_name="tabpfn-predictor", default_port=8762).run()
