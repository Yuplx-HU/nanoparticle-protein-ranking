"""covariate-shift skill — MCP/HTTP gateway plugin.

Three exports: build(skill_dir, env) / register(mcp) / http_routes().
Standalone: python server.py [--http --port=8761]

Diagnoses covariate shift in grouped tabular data: whether the feature values
are interchangeable with the group label, which features drive it, and whether
collecting more samples can close it. Heavy libs (sklearn / matplotlib) load
lazily inside core.py functions.
"""
import importlib.util as _ilu
from pathlib import Path

from utils.env import env_getter
from utils.params import parse_bool, parse_int, parse_float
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
    _env = env_getter(env)
    core_mod = _load_core(skill_dir)
    _state = {"env": _env, "core_mod": core_mod,
              "analyzer": core_mod.CovariateShiftAnalyzer()}


def _check():
    ensure_built(_state, "covariate-shift")


def _a():
    return _state["analyzer"]


# ---- business functions -------------------------------------------------

def _cs_detect(input_csv, group_col, feature_cols, n_folds=5, random_state=1412):
    _check()
    return _a().detect(input_csv, group_col, feature_cols,
                       n_folds=int(n_folds), random_state=int(random_state))


def _cs_icc(input_csv, group_col, feature_cols):
    _check()
    return _a().icc(input_csv, group_col, feature_cols)


def _cs_attribute(input_csv, group_col, feature_cols, n_folds=5, random_state=1412):
    _check()
    return _a().attribute(input_csv, group_col, feature_cols,
                          n_folds=int(n_folds), random_state=int(random_state))


def _cs_overlap(input_csv, group_col, feature_cols, k=5, random_state=1412):
    _check()
    return _a().overlap(input_csv, group_col, feature_cols,
                        k=int(k), random_state=int(random_state))


def _cs_learning_curve(input_csv, target_col, group_col, feature_cols,
                       n_repeats=20, random_state=1412):
    _check()
    return _a().learning_curve(input_csv, target_col, group_col, feature_cols,
                               n_repeats=int(n_repeats), random_state=int(random_state))


def _cs_sample_size(input_csv, target_col, group_col, feature_cols,
                    target_r2=0.0, n_repeats=20, random_state=1412):
    _check()
    return _a().sample_size(input_csv, target_col, group_col, feature_cols,
                            target_r2=float(target_r2), n_repeats=int(n_repeats),
                            random_state=int(random_state))


def _cs_viz_embedding(input_csv, group_col, feature_cols, method="tsne",
                      out_dir="output/figures", random_state=1412):
    _check()
    return _a().viz_embedding(input_csv, group_col, feature_cols,
                              method=method, out_dir=out_dir,
                              random_state=int(random_state))


def _cs_viz_attribution(input_csv, group_col, feature_cols, n_folds=5,
                        out_dir="output/figures", random_state=1412):
    _check()
    return _a().viz_attribution(input_csv, group_col, feature_cols,
                                n_folds=int(n_folds), out_dir=out_dir,
                                random_state=int(random_state))


def _cs_viz_learning_curve(input_csv, target_col, group_col, feature_cols,
                           target_r2=0.0, n_repeats=20, out_dir="output/figures",
                           random_state=1412):
    _check()
    return _a().viz_learning_curve(input_csv, target_col, group_col, feature_cols,
                                   target_r2=float(target_r2), n_repeats=int(n_repeats),
                                   out_dir=out_dir, random_state=int(random_state))


def register(mcp) -> None:
    @mcp.tool()
    def cs_detect(input_csv: str, group_col: str, feature_cols: str,
                  n_folds: int = 5, random_state: int = 1412):
        """Detect covariate shift: how well features predict the group label (domain discriminator)."""
        _check()
        return _cs_detect(input_csv, group_col, feature_cols, n_folds, random_state)

    @mcp.tool()
    def cs_icc(input_csv: str, group_col: str, feature_cols: str):
        """Per-feature ICC: fraction of each numeric feature's variance explained by the group."""
        _check()
        return _cs_icc(input_csv, group_col, feature_cols)

    @mcp.tool()
    def cs_attribute(input_csv: str, group_col: str, feature_cols: str,
                     n_folds: int = 5, random_state: int = 1412):
        """Attribute shift to features: single-feature group-classification accuracy per feature."""
        _check()
        return _cs_attribute(input_csv, group_col, feature_cols, n_folds, random_state)

    @mcp.tool()
    def cs_overlap(input_csv: str, group_col: str, feature_cols: str,
                   k: int = 5, random_state: int = 1412):
        """Intuitive shift measure: fraction of a sample's k neighbours from a different group."""
        _check()
        return _cs_overlap(input_csv, group_col, feature_cols, k, random_state)

    @mcp.tool()
    def cs_learning_curve(input_csv: str, target_col: str, group_col: str,
                          feature_cols: str, n_repeats: int = 20, random_state: int = 1412):
        """Whether more training groups help: cross-group R2 vs #training groups."""
        _check()
        return _cs_learning_curve(input_csv, target_col, group_col, feature_cols,
                                  n_repeats, random_state)

    @mcp.tool()
    def cs_sample_size(input_csv: str, target_col: str, group_col: str,
                       feature_cols: str, target_r2: float = 0.0,
                       n_repeats: int = 20, random_state: int = 1412):
        """Estimate how many groups are needed to reach a target cross-group R2 (or unreachable)."""
        _check()
        return _cs_sample_size(input_csv, target_col, group_col, feature_cols,
                               target_r2, n_repeats, random_state)

    @mcp.tool()
    def cs_viz_embedding(input_csv: str, group_col: str, feature_cols: str,
                         method: str = "tsne", out_dir: str = "output/figures",
                         random_state: int = 1412):
        """2-D embedding (PCA / t-SNE) of the feature space coloured by group."""
        _check()
        return _cs_viz_embedding(input_csv, group_col, feature_cols, method,
                                 out_dir, random_state)

    @mcp.tool()
    def cs_viz_attribution(input_csv: str, group_col: str, feature_cols: str,
                           n_folds: int = 5, out_dir: str = "output/figures",
                           random_state: int = 1412):
        """Horizontal bar chart of per-feature covariate-shift contribution."""
        _check()
        return _cs_viz_attribution(input_csv, group_col, feature_cols, n_folds,
                                   out_dir, random_state)

    @mcp.tool()
    def cs_viz_learning_curve(input_csv: str, target_col: str, group_col: str,
                              feature_cols: str, target_r2: float = 0.0,
                              n_repeats: int = 20, out_dir: str = "output/figures",
                              random_state: int = 1412):
        """Line-and-error plot of cross-group R2 vs training groups."""
        _check()
        return _cs_viz_learning_curve(input_csv, target_col, group_col, feature_cols,
                                      target_r2, n_repeats, out_dir, random_state)


def http_routes() -> dict:
    return {
        "/cs_detect": lambda p, b: _check() or _cs_detect(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_int(p.get("n_folds", b.get("n_folds", 5)), default=5, name="n_folds"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_icc": lambda p, b: _check() or _cs_icc(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
        ),
        "/cs_attribute": lambda p, b: _check() or _cs_attribute(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_int(p.get("n_folds", b.get("n_folds", 5)), default=5, name="n_folds"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_overlap": lambda p, b: _check() or _cs_overlap(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_int(p.get("k", b.get("k", 5)), default=5, name="k"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_learning_curve": lambda p, b: _check() or _cs_learning_curve(
            p.get("input_csv", b.get("input_csv")),
            p.get("target_col", b.get("target_col")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_int(p.get("n_repeats", b.get("n_repeats", 20)), default=20, name="n_repeats"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_sample_size": lambda p, b: _check() or _cs_sample_size(
            p.get("input_csv", b.get("input_csv")),
            p.get("target_col", b.get("target_col")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_float(p.get("target_r2", b.get("target_r2", 0.0)), default=0.0, name="target_r2"),
            parse_int(p.get("n_repeats", b.get("n_repeats", 20)), default=20, name="n_repeats"),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_viz_embedding": lambda p, b: _check() or _cs_viz_embedding(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            p.get("method", b.get("method", "tsne")),
            p.get("out_dir", b.get("out_dir", "output/figures")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_viz_attribution": lambda p, b: _check() or _cs_viz_attribution(
            p.get("input_csv", b.get("input_csv")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_int(p.get("n_folds", b.get("n_folds", 5)), default=5, name="n_folds"),
            p.get("out_dir", b.get("out_dir", "output/figures")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
        "/cs_viz_learning_curve": lambda p, b: _check() or _cs_viz_learning_curve(
            p.get("input_csv", b.get("input_csv")),
            p.get("target_col", b.get("target_col")),
            p.get("group_col", b.get("group_col")),
            p.get("feature_cols", b.get("feature_cols")),
            parse_float(p.get("target_r2", b.get("target_r2", 0.0)), default=0.0, name="target_r2"),
            parse_int(p.get("n_repeats", b.get("n_repeats", 20)), default=20, name="n_repeats"),
            p.get("out_dir", b.get("out_dir", "output/figures")),
            parse_int(p.get("random_state", b.get("random_state", 1412)), default=1412, name="random_state"),
        ),
    }


if __name__ == "__main__":
    from utils.env import skill_bootstrap
    from utils.http_server import SkillServer
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    SkillServer(register, http_routes, mcp_name="covariate-shift", default_port=8761).run()