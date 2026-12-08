"""data-transformation skill — MCP/HTTP plugin + in-process call interface.

Three exports: build(skill_dir, env) / register(mcp) / http_routes().
Business functions (trans_outlier_report / trans_standardize /
trans_discretize) are also callable directly in-process.
"""
from __future__ import annotations

import importlib.util as _ilu
from pathlib import Path

import pandas as pd

from utils.env import env_getter
from utils.plot import load_local_plotting
from utils.state import ensure_built

_state = None


def _load_core(skill_dir: Path):
    sd = Path(skill_dir).resolve()
    spec = _ilu.spec_from_file_location(
        f"core_{sd.name.replace('-', '_')}", str(sd / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(skill_dir: Path, env: dict | None = None) -> None:
    global _state
    env_getter(env)
    core = _load_core(skill_dir)
    _state = {"core": core.DataTransformer(),
              "plot": load_local_plotting(skill_dir)}


def _check():
    ensure_built(_state, "data-transformation")


def trans_outlier_report(data_path: str, columns=None, iqr_k: float = 1.5,
                         z_thresh: float = 3.0, alpha: float = 0.05,
                         out_dir: str = "", formats=("png",),
                         focus: str | None = None) -> dict:
    _check()
    r = _state["core"].outlier_report(data_path, columns, iqr_k, z_thresh, alpha)
    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    table = table_dir / "outlier_report.csv"
    pd.DataFrame(r["report"]).to_csv(table, index=False)
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = _state["plot"]["outlier_box"](r["frame"], r["columns"], str(fig_dir),
                                        "outlier_box", tuple(formats), focus=focus)
    return {"table": str(table.resolve()), "report": r["report"],
            "n_rows": r["n_rows"], "figure": fig, "params": r["params"]}


def trans_standardize(data_path: str, column: str, methods="minmax,zscore",
                      out_dir: str = "", formats=("png",)) -> dict:
    _check()
    r = _state["core"].standardize(data_path, column, methods)
    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    table = table_dir / f"{column}_standardized.csv"
    summary = table_dir / f"{column}_standardize_summary.csv"
    r["frame"].to_csv(table, index=False)
    pd.DataFrame(r["summary"]).to_csv(summary, index=False)
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = _state["plot"]["standardize_compare"](
        r["frame"], column, str(fig_dir), f"{column}_standardize", tuple(formats))
    return {"table": str(table.resolve()), "summary": str(summary.resolve()),
            "summary_rows": r["summary"], "figure": fig,
            "column": column, "methods": r["methods"]}


def trans_discretize(data_path: str, column: str, strategy: str = "equal_freq",
                     n_bins: int = 5, edges=None, out_dir: str = "",
                     formats=("png",)) -> dict:
    _check()
    r = _state["core"].discretize(data_path, column, strategy, n_bins, edges)
    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    table = table_dir / f"{column}_binned.csv"
    counts = table_dir / f"{column}_bin_counts.csv"
    r["frame"].to_csv(table, index=False)
    pd.DataFrame(r["counts"]).to_csv(counts, index=False)
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = _state["plot"]["bin_counts"](r["counts"], column, str(fig_dir),
                                       f"{column}_bin_counts", tuple(formats))
    return {"table": str(table.resolve()), "counts": str(counts.resolve()),
            "count_rows": r["counts"], "edges": r["edges"],
            "figure": fig, "column": column, "strategy": strategy}


def register(mcp) -> None:
    from utils.params import parse_float, parse_int
    _check()

    @mcp.tool(name="trans_outlier_report")
    def outlier_tool(data_path: str, columns: str = "", iqr_k: float = 1.5,
                     z_thresh: float = 3.0, alpha: float = 0.05,
                     out_dir: str = "", formats: str = "png") -> dict:
        """IQR / Z-score / Shapiro / Grubbs outlier report for numeric columns."""
        cols = [c.strip() for c in columns.split(",") if c.strip()] or None
        return trans_outlier_report(data_path, cols, iqr_k, z_thresh, alpha, out_dir,
                                    tuple(f.strip() for f in formats.split(",")))

    @mcp.tool(name="trans_standardize")
    def standardize_tool(data_path: str, column: str, methods: str = "minmax,zscore",
                         out_dir: str = "", formats: str = "png") -> dict:
        """Min-max and/or z-score standardization of one numeric column."""
        return trans_standardize(data_path, column, methods, out_dir,
                                 tuple(f.strip() for f in formats.split(",")))

    @mcp.tool(name="trans_discretize")
    def discretize_tool(data_path: str, column: str, strategy: str = "equal_freq",
                        n_bins: int = 5, edges: str = "", out_dir: str = "",
                        formats: str = "png") -> dict:
        """Bin a numeric column; return per-bin sample counts and a bar chart."""
        e = [float(x) for x in edges.split(",") if x.strip()] or None
        return trans_discretize(data_path, column, strategy, n_bins, e, out_dir,
                                tuple(f.strip() for f in formats.split(",")))


def http_routes() -> dict:
    from utils.params import parse_float, parse_int
    _check()
    return {
        "/trans_outlier_report": lambda p, b: trans_outlier_report(
            p.get("data_path", b.get("data_path")),
            p.get("columns", b.get("columns")),
            parse_float(p.get("iqr_k", b.get("iqr_k", 1.5)), name="iqr_k"),
            parse_float(p.get("z_thresh", b.get("z_thresh", 3.0)), name="z_thresh"),
            parse_float(p.get("alpha", b.get("alpha", 0.05)), name="alpha"),
            p.get("out_dir", b.get("out_dir", "")),
        ),
        "/trans_standardize": lambda p, b: trans_standardize(
            p.get("data_path", b.get("data_path")),
            p.get("column", b.get("column")),
            p.get("methods", b.get("methods", "minmax,zscore")),
            p.get("out_dir", b.get("out_dir", "")),
        ),
        "/trans_discretize": lambda p, b: trans_discretize(
            p.get("data_path", b.get("data_path")),
            p.get("column", b.get("column")),
            p.get("strategy", b.get("strategy", "equal_freq")),
            parse_int(p.get("n_bins", b.get("n_bins", 5)), name="n_bins"),
            p.get("edges", b.get("edges")),
            p.get("out_dir", b.get("out_dir", "")),
        ),
    }


if __name__ == "__main__":
    from utils.env import skill_bootstrap
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    from utils.http_server import SkillServer
    SkillServer(register, http_routes, mcp_name="data-transformation",
                default_port=8761).run()
