"""data-imputation skill — MCP/HTTP gateway plugin + business logic.

Three exports: build(skill_dir, env) / register(mcp) / http_routes().
Standalone: python server.py [--http --port=8761]

Four independent endpoints, one per imputation method:
  * imp_impute_median — per-column median / mode
  * imp_impute_knn    — KNN on the numeric block
  * imp_impute_model  — iterative (sklearn IterativeImputer) on the numeric block
  * imp_impute_mice   — MICE (miceforest, LightGBM chained equations), m datasets

Model-based imputation uses sklearn's internal estimators; it does not call
external modelling skills (avoids a cyclic pipeline dependency).
sklearn loads lazily inside core.py so build() stays import-free of heavy deps.
"""
import importlib.util as _ilu
import json
from pathlib import Path

from utils.env import env_getter
from utils.plot import load_local_plotting
from utils.state import ensure_built


_state = None


def _load_core(skill_dir: Path):
    """Load core.py under a UNIQUE sys.modules name (§3.3)."""
    sd = Path(skill_dir).resolve()
    spec = _ilu.spec_from_file_location(
        f"core_{sd.name.replace('-', '_')}", str(sd / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(skill_dir: Path, env: dict | None = None) -> None:
    global _state
    _env = env_getter(env)
    core_mod = _load_core(skill_dir)
    plot_mod = load_local_plotting(skill_dir)
    _state = {
        "env": _env,
        "core_mod": core_mod,
        "imputer": core_mod.DataImputer(),
        "plot_mod": plot_mod,
    }


def _check():
    ensure_built(_state, "data-imputation")


def _parse_strategy_paths(v):
    """Accept a dict directly (JSON body) or a JSON-encoded string."""
    if not v:
        return None
    if isinstance(v, dict):
        return v
    try:
        parsed = json.loads(v)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _parse_skip_columns(v):
    """Normalise skip_columns to a list (or None).

    Accepts None / empty, a list, a comma-separated string, or a JSON-encoded
    list (as produced by an HTTP form body). Core also defends against strings,
    so this is belt-and-braces for the wrapper layer.
    """
    if v is None or v == "":
        return None
    if isinstance(v, list):
        return [str(c).strip() for c in v if str(c).strip()]
    s = str(v).strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(c).strip() for c in parsed if str(c).strip()]
    except Exception:
        pass
    return [p.strip() for p in s.split(",") if p.strip()]


def imp_impute_median(data_path: str, out_dir: str, skip_columns=None):
    """Median (numeric) / mode (categorical) per-column imputation."""
    _check()
    return _state["imputer"].impute_median(
        data_path=data_path, out_dir=out_dir,
        skip_columns=_parse_skip_columns(skip_columns))


def imp_impute_knn(data_path: str, out_dir: str, k: int = 5, skip_columns=None):
    """KNN imputation on the numeric block; categorical -> mode."""
    _check()
    return _state["imputer"].impute_knn(
        data_path=data_path, out_dir=out_dir, k=int(k),
        skip_columns=_parse_skip_columns(skip_columns))


def imp_impute_model(data_path: str, out_dir: str,
                     estimator: str = "ert", random_state: int = 1412,
                     max_iter: int = 20, tol: float = 1e-3,
                     initial_strategy: str = "mean",
                     imputation_order: str = "ascending",
                     sample_posterior: bool = False,
                     n_nearest_features: int | None = None,
                     skip_columns=None):
    """Iterative (model-based) imputation on the numeric block; categorical -> mode."""
    _check()
    return _state["imputer"].impute_model(
        data_path=data_path, out_dir=out_dir, estimator=estimator,
        random_state=int(random_state), max_iter=int(max_iter), tol=float(tol),
        initial_strategy=initial_strategy, imputation_order=imputation_order,
        sample_posterior=bool(sample_posterior),
        n_nearest_features=n_nearest_features,
        skip_columns=_parse_skip_columns(skip_columns))


def imp_impute_mice(data_path: str, out_dir: str,
                    num_datasets: int = 5, iterations: int = 10,
                    imputation_order: str = "ascending",
                    mean_match_candidates: int = 5,
                    mean_match_strategy: str = "normal",
                    random_state: int = 1412, skip_columns=None):
    """Multiple Imputation by Chained Equations (miceforest) on the numeric block."""
    _check()
    return _state["imputer"].impute_mice(
        data_path=data_path, out_dir=out_dir, num_datasets=int(num_datasets),
        iterations=int(iterations), imputation_order=imputation_order,
        mean_match_candidates=int(mean_match_candidates),
        mean_match_strategy=mean_match_strategy, random_state=int(random_state),
        skip_columns=_parse_skip_columns(skip_columns))


def imp_impute_compare(base_dir: str = "", out_dir: str = "",
                       top_n_dist: int = 4, original_path: str = "",
                       strategy_paths: dict | None = None,
                       min_missing_pct: float = 0.0,
                       max_missing_pct: float = 0.95,
                       per_column: bool = True) -> dict:
    """Compare pre- vs post-imputation feature tables across strategies.

    Either pass a directory tree (base_dir with features/ and
    imputed/<strategy>/) or explicit paths (original_path +
    strategy_paths={label: csv}). Generates a distribution-comparison panel
    and a filled-value fidelity panel with 1-Wasserstein distance. When
    per_column=True (default), an additional single figure is written for
    every column that has missing values (distribution + fidelity), alongside
    the composite figures.
    """
    _check()
    from utils.params import parse_bool
    plot_all = _state["plot_mod"]["plot_all"]
    return plot_all(
        base_dir or "",
        out_dir or "",
        top_n_dist=int(top_n_dist),
        original_path=original_path or None,
        strategy_paths=strategy_paths,
        min_missing_pct=float(min_missing_pct),
        max_missing_pct=float(max_missing_pct),
        per_column=parse_bool(per_column),
    )


def register(mcp) -> None:
    @mcp.tool(name="imp_impute_median")
    def imp_impute_median_tool(data_path: str, out_dir: str, skip_columns=None):
        """Median (numeric) / mode (categorical) per-column imputation.

        skip_columns: column name(s) to exclude from imputation and from use as
        predictors (e.g. prediction targets) — passed through unchanged.
        """
        return imp_impute_median(data_path, out_dir, skip_columns)

    @mcp.tool(name="imp_impute_knn")
    def imp_impute_knn_tool(data_path: str, out_dir: str, k: int = 5,
                            skip_columns=None):
        """KNN imputation on the numeric block; categorical -> mode.

        skip_columns: column name(s) to exclude from imputation and from use as
        predictors (e.g. prediction targets) — passed through unchanged.
        """
        return imp_impute_knn(data_path, out_dir, k, skip_columns)

    @mcp.tool(name="imp_impute_model")
    def imp_impute_model_tool(data_path: str, out_dir: str,
                              estimator: str = "ert", random_state: int = 1412,
                              max_iter: int = 20, tol: float = 1e-3,
                              initial_strategy: str = "mean",
                              imputation_order: str = "ascending",
                              sample_posterior: bool = False,
                              n_nearest_features: int | None = None,
                              skip_columns=None):
        """Iterative (model-based) imputation on the numeric block; categorical -> mode.

        skip_columns: column name(s) to exclude from imputation and from use as
        predictors (e.g. prediction targets) — passed through unchanged.
        """
        return imp_impute_model(
            data_path, out_dir, estimator, random_state, max_iter, tol,
            initial_strategy, imputation_order,
            sample_posterior, n_nearest_features, skip_columns)

    @mcp.tool(name="imp_impute_mice")
    def imp_impute_mice_tool(data_path: str, out_dir: str,
                            num_datasets: int = 5, iterations: int = 10,
                            imputation_order: str = "ascending",
                            mean_match_candidates: int = 5,
                            mean_match_strategy: str = "normal",
                            random_state: int = 1412, skip_columns=None):
        """Multiple Imputation by Chained Equations (miceforest) on the numeric block.

        Produces `num_datasets` (m) complete datasets; dataset 0 is written to
        features.csv, datasets 1..m-1 to imputed_<i>.csv for Rubin's-rules
        pooling. skip_columns are excluded from imputation and from use as
        predictors (e.g. prediction targets) — passed through unchanged.
        """
        return imp_impute_mice(
            data_path, out_dir, num_datasets, iterations, imputation_order,
            mean_match_candidates, mean_match_strategy, random_state,
            skip_columns)

    @mcp.tool(name="viz_impute_compare")
    def imp_impute_compare_tool(base_dir: str = "", out_dir: str = "",
                               top_n_dist: int = 4, original_path: str = "",
                               strategy_paths: dict | None = None,
                               min_missing_pct: float = 0.0,
                               max_missing_pct: float = 0.95,
                               per_column: bool = True) -> dict:
        """Compare pre- vs post-imputation feature tables across strategies."""
        return imp_impute_compare(
            base_dir, out_dir, top_n_dist, original_path, strategy_paths,
            min_missing_pct, max_missing_pct, per_column)


def http_routes() -> dict:
    from utils.params import parse_int, parse_float, parse_bool
    return {
        "/imp_impute_median": lambda p, b: imp_impute_median(
            p.get("data_path", b.get("data_path")),
            p.get("out_dir", b.get("out_dir")),
            _parse_skip_columns(p.get("skip_columns", b.get("skip_columns"))),
        ),
        "/imp_impute_knn": lambda p, b: imp_impute_knn(
            p.get("data_path", b.get("data_path")),
            p.get("out_dir", b.get("out_dir")),
            parse_int(p.get("k", b.get("k", 5)), name="k"),
            _parse_skip_columns(p.get("skip_columns", b.get("skip_columns"))),
        ),
        "/imp_impute_model": lambda p, b: imp_impute_model(
            p.get("data_path", b.get("data_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("estimator", b.get("estimator", "ert")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            parse_int(p.get("max_iter", b.get("max_iter", 20)), name="max_iter"),
            parse_float(p.get("tol", b.get("tol", 1e-3)), name="tol"),
            p.get("initial_strategy", b.get("initial_strategy", "mean")),
            p.get("imputation_order", b.get("imputation_order", "ascending")),
            parse_bool(p.get("sample_posterior", b.get("sample_posterior", False))),
            (parse_int(p.get("n_nearest_features", b.get("n_nearest_features")), name="n_nearest_features")
             if p.get("n_nearest_features", b.get("n_nearest_features")) is not None else None),
            _parse_skip_columns(p.get("skip_columns", b.get("skip_columns"))),
        ),
        "/imp_impute_mice": lambda p, b: imp_impute_mice(
            p.get("data_path", b.get("data_path")),
            p.get("out_dir", b.get("out_dir")),
            parse_int(p.get("num_datasets", b.get("num_datasets", 5)), name="num_datasets"),
            parse_int(p.get("iterations", b.get("iterations", 10)), name="iterations"),
            p.get("imputation_order", b.get("imputation_order", "ascending")),
            parse_int(p.get("mean_match_candidates", b.get("mean_match_candidates", 5)),
                      name="mean_match_candidates"),
            p.get("mean_match_strategy", b.get("mean_match_strategy", "normal")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            _parse_skip_columns(p.get("skip_columns", b.get("skip_columns"))),
        ),
        "/viz_impute_compare": lambda p, b: imp_impute_compare(
            p.get("base_dir", b.get("base_dir", "")),
            p.get("out_dir", b.get("out_dir", "")),
            parse_int(p.get("top_n_dist", b.get("top_n_dist", 4)), name="top_n_dist"),
            p.get("original_path", b.get("original_path", "")),
            _parse_strategy_paths(p.get("strategy_paths",
                                        b.get("strategy_paths"))),
            parse_float(p.get("min_missing_pct", b.get("min_missing_pct", 0.0)),
                        name="min_missing_pct"),
            parse_float(p.get("max_missing_pct", b.get("max_missing_pct", 0.95)),
                        name="max_missing_pct"),
            parse_bool(p.get("per_column", b.get("per_column", True))),
        ),
    }


if __name__ == "__main__":
    from utils.env import skill_bootstrap
    from utils.http_server import SkillServer
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    SkillServer(register, http_routes, mcp_name="data-imputation", default_port=8761).run()
