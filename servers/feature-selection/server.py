"""feature-selection skill - MCP/HTTP gateway plugin + business logic.

Six feature-selection endpoints, one per method plus one focused view:
  * fs_lasso                  - L1 regularized screening + regularization path (Role 2)
  * fs_regularization_compare - Ridge/Lasso/ElasticNet test performance vs log10(alpha) (view)
  * fs_elasticnet             - ElasticNet (L1 + L2) ranking; collinearity-tolerant (Role 3)
  * fs_svm_rfe                - SVM recursive feature elimination (Role 3)
  * fs_rf                     - Random Forest importance ranking (Role 3)
  * fs_xgboost                - XGBoost importance ranking (Role 3)
  * fs_boruta                 - Boruta all-relevant (shadow-feature) selection (Role 3)

Each endpoint returns only its own ranking / selected set plus a self-describing
summary. It does NOT intersect, compare, or explain other methods - that is the
caller's job. See SKILL.md / references for the functional-role framework.

sklearn / xgboost and the local plotting module load lazily inside build() so
the gateway stays import-free of heavy deps at cold start.
"""
import importlib.util as _ilu
import json
from pathlib import Path
from typing import Union

from utils.env import env_getter
from utils.plot import load_local_plotting
from utils.state import ensure_built


_state = None


def _load_core(skill_dir: Path):
    """Load core.py under a UNIQUE sys.modules name (avoids name collisions)."""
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
        "selector": core_mod.FeatureSelector(),
        "plot_mod": plot_mod,
    }


def _check():
    ensure_built(_state, "feature-selection")


def _parse_list(v):
    """Normalise a list-ish param to a list of stripped strings (or None).

    Accepts None / empty, a list, a comma-separated string, or a JSON-encoded
    list (as passed by an HTTP form body).
    """
    if v is None or v == "":
        return None
    if isinstance(v, (list, tuple)):
        return [str(c).strip() for c in v if str(c).strip()]
    s = str(v).strip()
    if not s:
        return None
    try:
        parsed = __import__("json").loads(s)
        if isinstance(parsed, list):
            return [str(c).strip() for c in parsed if str(c).strip()]
    except Exception:
        pass
    return [p.strip() for p in s.split(",") if p.strip()]


def _opt_int(v, name):
    """Coerce an optional int param via utils.params (None -> None)."""
    from utils.params import parse_int
    if v is None or v == "":
        return None
    return parse_int(v, name=name)


def _opt_float(v, name):
    """Coerce an optional float param via utils.params (None -> None)."""
    from utils.params import parse_float
    if v is None or v == "":
        return None
    return parse_float(v, name=name)


def _maybe_plot(summary: dict, out_dir: str, plot: bool, top_for_plot: int = 30):
    """Delegate bar-chart generation to the plotting module, then patch summary.

    Called only when plot=True. Re-dumps summary.json so the on-disk file stays
    self-describing (it records the figure path).
    """
    if not plot:
        return summary
    paths = _state["plot_mod"]["plot_ranking_bar"](
        summary["ranking_csv"], summary["method"], out_dir,
        top_n=top_for_plot, ylabel=summary.get("ranking_ylabel", "score"))
    summary["bar_chart"] = paths.get("png")
    summary["bar_charts"] = paths
    with open(summary["summary_json"], "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


# ---------------------------------------------------------------------- #
# Wrapper functions (name == HTTP route)                                  #
# ---------------------------------------------------------------------- #


def fs_lasso(X_path: str, out_dir: str, y_path: str = None,
                  target_col: str = None, task: str = "classification",
                  cv_folds: int = 5, c_min: float = 0.001, c_max: float = 31.62,
                  path_n: int = 30, cv_n: int = 10, svm_rfe_top: int = 20,
                  subsample=None, random_state: int = 1412, plot: bool = True,
                  standardize: bool = True, svm_rfe_C: float = 1.0,
                  svm_rfe_class_weight="balanced", svm_rfe_scorer=None,
                  svm_rfe_kernel: str = "linear", svm_rfe_gamma: str = "scale",
                  svm_rfe_degree: int = 3, svm_rfe_max_iter: int = 5000):
    """LASSO regularization path + CV-selected lambda.min/lambda.1se + SVM-RFE
    parallel panel (glmnet-style three-panel figure).

    The parallel SVM-RFE panel honours the same knobs as the standalone
    /fs_svm_rfe endpoint (svm_rfe_C / svm_rfe_class_weight / svm_rfe_scorer /
    svm_rfe_kernel / svm_rfe_gamma / svm_rfe_degree / svm_rfe_max_iter) so the
    two rank consistently.
    """
    _check()
    from utils.params import parse_bool, parse_float, parse_int
    summary = _state["selector"].fs_lasso(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, cv_folds=int(cv_folds),
        c_min=parse_float(c_min, name="c_min"),
        c_max=parse_float(c_max, name="c_max"),
        path_n=int(path_n), cv_n=int(cv_n),
        svm_rfe_top=int(svm_rfe_top),
        subsample=_opt_float(subsample, "subsample"),
        random_state=int(random_state),
        standardize=parse_bool(standardize),
        svm_rfe_C=parse_float(svm_rfe_C, name="svm_rfe_C"),
        svm_rfe_class_weight=svm_rfe_class_weight,
        svm_rfe_scorer=svm_rfe_scorer,
        svm_rfe_kernel=svm_rfe_kernel,
        svm_rfe_gamma=svm_rfe_gamma,
        svm_rfe_degree=parse_int(svm_rfe_degree, name="svm_rfe_degree"),
        svm_rfe_max_iter=parse_int(svm_rfe_max_iter, name="svm_rfe_max_iter"))
    if plot:
        paths = _state["plot_mod"]["plot_lasso_tripanel"](
            out_dir, cv_folds=int(cv_folds), svm_rfe_top=int(svm_rfe_top))
        summary["tripanel_png"] = paths.get("png")
        summary.setdefault("artifacts", {})["tripanel_png"] = paths.get("png")
        with open(summary["summary_json"], "w") as f:
            json.dump(summary, f, indent=2, default=str)
    return summary


def fs_regularization_compare(X_path: str, out_dir: str, y_path: str = None,
                              target_col: str = None, task: str = "regression",
                              alpha_min: float = 1e-4, alpha_max: float = 10.0,
                              alpha_n: int = 30, l1_ratio: float = 0.5,
                              cv_folds: int = 5, test_size: float = 0.25,
                              random_state: int = 1412, standardize: bool = True,
                              plot: bool = True):
    """Compare Ridge / Lasso / ElasticNet on a held-out test set across a grid of
    regularization strengths - the article-style "regularization path" of
    generalization performance (x = log10(alpha), y = test R^2 / accuracy for the
    three linear regularizers). The complement of fs_lasso's coefficient path:
    instead of "which features enter the model", it shows how much regularization
    (and which penalty) the data tolerates before predictive performance collapses.
    For classification: Ridge->RidgeClassifier, Lasso->LogisticRegression(l1,
    liblinear), ElasticNet->SGDClassifier(elasticnet, saga-free). Set test_size=0
    (or None) to score by CV instead of a single hold-out.
    """
    _check()
    from utils.params import parse_bool, parse_float, parse_int
    summary = _state["selector"].fs_regularization_compare(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task,
        alpha_min=parse_float(alpha_min, name="alpha_min"),
        alpha_max=parse_float(alpha_max, name="alpha_max"),
        alpha_n=int(alpha_n),
        l1_ratio=parse_float(l1_ratio, name="l1_ratio"),
        cv_folds=int(cv_folds),
        test_size=parse_float(test_size, name="test_size"),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    if plot:
        try:
            paths = _state["plot_mod"]["plot_regularization_compare"](out_dir)
            summary["figures"] = paths
            summary.setdefault("artifacts", {})["figure"] = paths.get("png")
            with open(summary["summary_json"], "w") as f:
                json.dump(summary, f, indent=2, default=str)
        except Exception:
            pass
    return summary


def fs_elasticnet(X_path: str, out_dir: str, y_path: str = None,
                  target_col: str = None, task: str = "classification",
                  cv_folds: int = 5, alpha_min: float = 0.001,
                  alpha_max: float = 10.0, alpha_n: int = 20,
                  l1_ratio: float = 0.5, top_k=None,
                  feature_columns=None, id_columns=None,
                  random_state: int = 1412, plot: bool = True,
                  standardize: bool = True):
    """ElasticNet (L1 + L2) feature selection (Role 3 - ranking).

    The generalization of LASSO that mixes an L1 penalty (sparse feature
    selection) with an L2 penalty (grouping / collinearity tolerance). Best when
    candidate features are correlated: L2 keeps strongly-correlated predictors
    together instead of arbitrarily dropping one like pure LASSO.

    Task-adaptive knobs: l1_ratio (1 ~ LASSO, 0 ~ Ridge), alpha grid
    (regression & classification - SGDClassifier(elasticnet) for the latter,
    stable replacement for the crash-prone saga solver), top_k cutoff,
    class_weight via 'balanced' (classification).
    """
    _check()
    from utils.params import parse_bool, parse_float, parse_int
    summary = _state["selector"].fs_elasticnet(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, cv_folds=int(cv_folds),
        alpha_min=parse_float(alpha_min, name="alpha_min"),
        alpha_max=parse_float(alpha_max, name="alpha_max"),
        alpha_n=int(alpha_n),
        l1_ratio=parse_float(l1_ratio, name="l1_ratio"),
        top_k=_opt_float(top_k, "top_k"),
        feature_columns=_parse_list(feature_columns),
        id_columns=_parse_list(id_columns),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    return _maybe_plot(summary, out_dir, plot)


def fs_svm_rfe(X_path: str, out_dir: str, y_path: str = None,
               target_col: str = None, task: str = "classification",
               kernel: str = "linear", n_features_to_select=None,
               step: float = 1, top_k: Union[int, float, None] = None,
               C: float = 1.0, cv: int = 5, c_min: float = 0.01,
               c_max=None, c_n: int = 6, class_weight=None, scorer=None,
               gamma: str = "scale", degree: int = 3,
               min_features_to_select: int = 1, max_iter: int = 5000,
               feature_columns=None, id_columns=None, random_state: int = 1412,
               plot: bool = True, standardize: bool = True):
    """SVM recursive feature elimination with cross-validated count (RFECV).

    When c_max is set, sweeps a log C-grid [c_min, c_max] of c_n values, each
    fitted with RFECV, and picks the C with the best CV score. Produces the
    RFECV process curve (plot_rfe_cv_curve) in addition to the ranking bar.

    Task-adaptive knobs: class_weight (imbalanced targets), scorer (metric),
    gamma/degree (non-linear kernels), min_features_to_select (RFECV floor),
    max_iter (SVM convergence).
    """
    _check()
    from utils.params import parse_bool, parse_float, parse_int
    summary = _state["selector"].fs_svm_rfe(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, kernel=kernel,
        n_features_to_select=_opt_int(n_features_to_select, "n_features_to_select"),
        step=float(step), top_k=_opt_float(top_k, "top_k"),
        C=parse_float(C, name="C"),
        cv=parse_int(cv, name="cv"),
        c_min=parse_float(c_min, name="c_min"),
        c_max=_opt_float(c_max, "c_max"),
        c_n=parse_int(c_n, name="c_n"),
        class_weight=class_weight, scorer=scorer,
        gamma=gamma, degree=parse_int(degree, name="degree"),
        min_features_to_select=parse_int(min_features_to_select,
                                         name="min_features_to_select"),
        max_iter=parse_int(max_iter, name="max_iter"),
        feature_columns=_parse_list(feature_columns),
        id_columns=_parse_list(id_columns),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    if plot:
        paths = _state["plot_mod"]["plot_rfe_cv_curve"](out_dir)
        summary["cv_curve_png"] = paths.get("png")
        summary.setdefault("artifacts", {})["cv_curve_png"] = paths.get("png")
        with open(summary["summary_json"], "w") as f:
            json.dump(summary, f, indent=2, default=str)
    return _maybe_plot(summary, out_dir, plot)


def fs_rf(X_path: str, out_dir: str, y_path: str = None,
          target_col: str = None, task: str = "classification",
          importance_type: str = "gini", n_estimators: int = 300,
          top_k: Union[int, float, None] = None, class_weight=None,
          max_depth=None, min_samples_leaf: int = 1, max_features: str = "sqrt",
          n_repeats: int = 5, feature_columns=None, id_columns=None,
          random_state: int = 1412, plot: bool = True, standardize: bool = True):
    """Random Forest importance ranking (gini / permutation).

    Task-adaptive knobs: class_weight (imbalanced targets), max_depth /
    min_samples_leaf / max_features (tree capacity), n_repeats (permutation
    stability).
    """
    _check()
    from utils.params import parse_bool, parse_int
    summary = _state["selector"].fs_rf(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, importance_type=importance_type,
        n_estimators=int(n_estimators), top_k=_opt_float(top_k, "top_k"),
        class_weight=class_weight,
        max_depth=(None if max_depth in (None, "None", "")
                   else parse_int(max_depth, name="max_depth")),
        min_samples_leaf=parse_int(min_samples_leaf, name="min_samples_leaf"),
        max_features=max_features,
        n_repeats=parse_int(n_repeats, name="n_repeats"),
        feature_columns=_parse_list(feature_columns),
        id_columns=_parse_list(id_columns),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    return _maybe_plot(summary, out_dir, plot)


def fs_xgboost(X_path: str, out_dir: str, y_path: str = None,
               target_col: str = None, task: str = "classification",
               importance_type: str = "gain", n_estimators: int = 300,
               max_depth: int = 4, learning_rate: float = 0.1,
               subsample: float = 0.9, top_k: Union[int, float, None] = None,
               class_weight=None, reg_lambda: float = 1.0,
               reg_alpha: float = 0.0, colsample_bytree: float = 1.0,
               min_child_weight: float = 1.0, gamma: float = 0.0,
               feature_columns=None, id_columns=None,
               random_state: int = 1412, plot: bool = True,
               standardize: bool = True):
    """XGBoost importance ranking (gain / cover / weight).

    Task-adaptive knobs: class_weight (imbalanced targets -> sample weights),
    reg_lambda / reg_alpha (regularization), colsample_bytree / min_child_weight
    / gamma (capacity control).
    """
    _check()
    from utils.params import parse_bool, parse_float
    summary = _state["selector"].fs_xgboost(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, importance_type=importance_type,
        n_estimators=int(n_estimators), max_depth=int(max_depth),
        learning_rate=float(learning_rate), subsample=float(subsample),
        top_k=_opt_float(top_k, "top_k"), class_weight=class_weight,
        reg_lambda=parse_float(reg_lambda, name="reg_lambda"),
        reg_alpha=parse_float(reg_alpha, name="reg_alpha"),
        colsample_bytree=parse_float(colsample_bytree, name="colsample_bytree"),
        min_child_weight=parse_float(min_child_weight, name="min_child_weight"),
        gamma=parse_float(gamma, name="gamma"),
        feature_columns=_parse_list(feature_columns),
        id_columns=_parse_list(id_columns),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    return _maybe_plot(summary, out_dir, plot)


def fs_boruta(X_path: str, out_dir: str, y_path: str = None,
              target_col: str = None, task: str = "classification",
              n_estimators: int = 300, max_depth=None, perc: int = 100,
              alpha: float = 0.05, max_iter: int = 100, class_weight=None,
              top_k=None, feature_columns=None, id_columns=None,
              random_state: int = 1412, plot: bool = True,
              standardize: bool = True):
    """Boruta all-relevant feature selection (shadow-feature test on a Random Forest).

    Turns the ad-hoc "top-k by RF importance" into a statistically grounded
    confirmed / tentative / rejected decision. RF-based, so scale-invariant and
    immune to the weak-linear-signal problem that kills LASSO. Best used as a
    broad-candidate complement to the rf∩xgboost minimal core.

    Task-adaptive knobs: perc (shadow-percentile threshold; 100 strict / lower
    more inclusive), alpha (significance), max_iter (ceiling, early-stops),
    class_weight / max_depth (forwarded to the wrapped RF).
    """
    _check()
    from utils.params import parse_bool, parse_float, parse_int
    summary = _state["selector"].fs_boruta(
        X_path=X_path, out_dir=out_dir, y_path=y_path, target_col=target_col,
        task=task, n_estimators=int(n_estimators),
        max_depth=(None if max_depth in (None, "None", "") else
                   parse_int(max_depth, name="max_depth")),
        perc=parse_int(perc, name="perc"),
        alpha=parse_float(alpha, name="alpha"),
        max_iter=parse_int(max_iter, name="max_iter"),
        class_weight=class_weight,
        top_k=_opt_float(top_k, "top_k"),
        feature_columns=_parse_list(feature_columns),
        id_columns=_parse_list(id_columns),
        random_state=int(random_state),
        standardize=parse_bool(standardize))
    return _maybe_plot(summary, out_dir, plot)


def register(mcp) -> None:
    _check()


    @mcp.tool(name="fs_lasso")
    def fs_lasso_tool(X_path: str, out_dir: str, y_path: str = None,
                           target_col: str = None, task: str = "classification",
                           cv_folds: int = 5, c_min: float = 0.001,
                           c_max: float = 31.62, path_n: int = 30,
                           cv_n: int = 10, svm_rfe_top: int = 20,
                           subsample=None, random_state: int = 1412,
                           plot: bool = True, standardize: bool = True,
                           svm_rfe_C: float = 1.0,
                           svm_rfe_class_weight="balanced",
                           svm_rfe_scorer=None, svm_rfe_kernel: str = "linear",
                           svm_rfe_gamma: str = "scale", svm_rfe_degree: int = 3,
                           svm_rfe_max_iter: int = 5000):
        """LASSO regularization path + CV lambda.min/lambda.1se + SVM-RFE panel.

        svm_rfe_* : the parallel SVM-RFE panel uses the same knobs as the
        standalone /fs_svm_rfe endpoint (C / class_weight / scorer / kernel /
        gamma / degree / max_iter), so the two rank consistently.
        standardize (default True): z-score features before the path/CV -
        required for L1 to penalise multi-scale features comparably.
        """
        return fs_lasso(X_path, out_dir, y_path, target_col, task,
                             cv_folds, c_min, c_max, path_n, cv_n, svm_rfe_top,
                             subsample, random_state, plot, standardize,
                             svm_rfe_C, svm_rfe_class_weight, svm_rfe_scorer,
                             svm_rfe_kernel, svm_rfe_gamma, svm_rfe_degree,
                             svm_rfe_max_iter)


    @mcp.tool(name="fs_regularization_compare")
    def fs_regularization_compare_tool(X_path: str, out_dir: str, y_path: str = None,
                                      target_col: str = None, task: str = "regression",
                                      alpha_min: float = 1e-4, alpha_max: float = 10.0,
                                      alpha_n: int = 30, l1_ratio: float = 0.5,
                                      cv_folds: int = 5, test_size: float = 0.25,
                                      random_state: int = 1412, plot: bool = True,
                                      standardize: bool = True):
        """Ridge / Lasso / ElasticNet test-set performance vs log10(alpha).

        Plots the three linear regularizers' test metric (R^2 / accuracy) across a
        log alpha grid - the article-style regularization path of generalization
        performance. Complement to fs_lasso's coefficient path. Classification maps
        Ridge->RidgeClassifier, Lasso->LogisticRegression(l1), ElasticNet->
        SGDClassifier(elasticnet). test_size=0/None switches to CV scoring.
        """
        return fs_regularization_compare(X_path, out_dir, y_path, target_col, task,
                                         alpha_min, alpha_max, alpha_n, l1_ratio,
                                         cv_folds, test_size, random_state,
                                         standardize, plot)

    @mcp.tool(name="fs_elasticnet")
    def fs_elasticnet_tool(X_path: str, out_dir: str, y_path: str = None,
                          target_col: str = None, task: str = "classification",
                          cv_folds: int = 5, alpha_min: float = 0.001,
                          alpha_max: float = 10.0, alpha_n: int = 20,
                          l1_ratio: float = 0.5, top_k=None,
                          feature_columns=None, id_columns=None,
                          random_state: int = 1412, plot: bool = True,
                          standardize: bool = True):
        """ElasticNet (L1 + L2) feature selection (ranking).

        l1_ratio near 1 ~ LASSO (sparse), near 0 ~ Ridge (dense, groups
        correlated features). Tolerates collinearity better than pure LASSO - good
        for correlated descriptors (LSPR / size). Regression: ElasticNetCV over a
        log alpha grid. Classification: SGDClassifier(elasticnet) with best alpha by
        CV (stable replacement for the crash-prone saga solver). standardize
        (default True): z-score features.
        """
        return fs_elasticnet(X_path, out_dir, y_path, target_col, task,
                             cv_folds, alpha_min, alpha_max, alpha_n, l1_ratio,
                             top_k, feature_columns, id_columns, random_state,
                             plot, standardize)

    @mcp.tool(name="fs_svm_rfe")
    def fs_svm_rfe_tool(X_path: str, out_dir: str, y_path: str = None,
                        target_col: str = None, task: str = "classification",
                        kernel: str = "linear", n_features_to_select=None,
                        step: float = 1, top_k=None, C: float = 1.0,
                        cv: int = 5, c_min: float = 0.01, c_max=None,
                        c_n: int = 6, class_weight=None, scorer=None,
                        gamma: str = "scale", degree: int = 3,
                        min_features_to_select: int = 1, max_iter: int = 5000,
                        feature_columns=None, id_columns=None,
                        random_state: int = 1412, plot: bool = True,
                        standardize: bool = True):
        """SVM recursive feature elimination (ranking) with RFECV.

        c_max (optional): if set, sweeps a log C-grid [c_min, c_max] of c_n
        values (each RFECV) and picks the best-C fit - the SVM analog of the
        LASSO c_max sweep, with a CV score-vs-n_features process curve.
        class_weight / scorer / gamma / degree / min_features_to_select /
        max_iter : task-adaptive knobs (imbalanced targets, metric, non-linear
        kernels, RFECV floor, convergence).
        standardize (default True): z-score features so SVM margin weights are
        comparable across multi-scale features.
        """
        return fs_svm_rfe(X_path, out_dir, y_path, target_col, task, kernel,
                          n_features_to_select, step, top_k, C, cv, c_min,
                          c_max, c_n, class_weight, scorer, gamma, degree,
                          min_features_to_select, max_iter, feature_columns,
                          id_columns, random_state, plot, standardize)

    @mcp.tool(name="fs_rf")
    def fs_rf_tool(X_path: str, out_dir: str, y_path: str = None,
                   target_col: str = None, task: str = "classification",
                   importance_type: str = "gini", n_estimators: int = 300,
                   top_k=None, class_weight=None, max_depth=None,
                   min_samples_leaf: int = 1, max_features: str = "sqrt",
                   n_repeats: int = 5, feature_columns=None, id_columns=None,
                   random_state: int = 1412, plot: bool = True,
                   standardize: bool = True):
        """Random Forest importance ranking (gini / permutation).

        class_weight / max_depth / min_samples_leaf / max_features / n_repeats :
        task-adaptive knobs (imbalanced targets, tree capacity, permutation
        stability).
        standardize (default True): applied for consistency; tree splits are
        scale-invariant so it does not change RF ranking.
        """
        return fs_rf(X_path, out_dir, y_path, target_col, task,
                     importance_type, n_estimators, top_k, class_weight,
                     max_depth, min_samples_leaf, max_features, n_repeats,
                     feature_columns, id_columns, random_state, plot,
                     standardize)

    @mcp.tool(name="fs_xgboost")
    def fs_xgboost_tool(X_path: str, out_dir: str, y_path: str = None,
                        target_col: str = None, task: str = "classification",
                        importance_type: str = "gain", n_estimators: int = 300,
                        max_depth: int = 4, learning_rate: float = 0.1,
                        subsample: float = 0.9, top_k=None, class_weight=None,
                        reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                        colsample_bytree: float = 1.0,
                        min_child_weight: float = 1.0, gamma: float = 0.0,
                        feature_columns=None, id_columns=None,
                        random_state: int = 1412, plot: bool = True,
                        standardize: bool = True):
        """XGBoost importance ranking (gain / cover / weight).

        class_weight / reg_lambda / reg_alpha / colsample_bytree /
        min_child_weight / gamma : task-adaptive knobs (imbalanced targets,
        regularization, capacity control).
        standardize (default True): applied for consistency; tree splits are
        scale-invariant so it does not change XGBoost ranking.
        """
        return fs_xgboost(X_path, out_dir, y_path, target_col, task,
                          importance_type, n_estimators, max_depth,
                          learning_rate, subsample, top_k, class_weight,
                          reg_lambda, reg_alpha, colsample_bytree,
                          min_child_weight, gamma, feature_columns,
                          id_columns, random_state, plot, standardize)

    @mcp.tool(name="fs_boruta")
    def fs_boruta_tool(X_path: str, out_dir: str, y_path: str = None,
                       target_col: str = None, task: str = "classification",
                       n_estimators: int = 300, max_depth=None, perc: int = 100,
                       alpha: float = 0.05, max_iter: int = 100,
                       class_weight=None, top_k=None, feature_columns=None,
                       id_columns=None, random_state: int = 1412,
                       plot: bool = True, standardize: bool = True):
        """Boruta all-relevant feature selection (shadow-feature test on a RF).

        confirmed / tentative / rejected decision via shadow features. RF-based,
        scale-invariant, immune to weak-linear-signal failure. perc (100 strict /
        lower more inclusive), alpha (significance), max_iter (ceiling,
        early-stops), class_weight / max_depth (wrapped RF knobs).
        standardize (default True): applied for consistency; tree splits are
        scale-invariant so it does not change Boruta's decision.
        """
        return fs_boruta(X_path, out_dir, y_path, target_col, task,
                         n_estimators, max_depth, perc, alpha, max_iter,
                         class_weight, top_k, feature_columns, id_columns,
                         random_state, plot, standardize)


def http_routes() -> dict:
    from utils.params import parse_int, parse_float, parse_bool
    _check()
    return {
        "/fs_lasso": lambda p, b: fs_lasso(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            parse_int(p.get("cv_folds", b.get("cv_folds", 5)), name="cv_folds"),
            parse_float(p.get("c_min", b.get("c_min", 0.001)), name="c_min"),
            parse_float(p.get("c_max", b.get("c_max", 31.62)), name="c_max"),
            parse_int(p.get("path_n", b.get("path_n", 30)), name="path_n"),
            parse_int(p.get("cv_n", b.get("cv_n", 10)), name="cv_n"),
            parse_int(p.get("svm_rfe_top", b.get("svm_rfe_top", 20)),
                      name="svm_rfe_top"),
            _opt_float(p.get("subsample", b.get("subsample")), "subsample"),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
            parse_float(p.get("svm_rfe_C", b.get("svm_rfe_C", 1.0)),
                        name="svm_rfe_C"),
            p.get("svm_rfe_class_weight", b.get("svm_rfe_class_weight", "balanced")),
            p.get("svm_rfe_scorer", b.get("svm_rfe_scorer")),
            p.get("svm_rfe_kernel", b.get("svm_rfe_kernel", "linear")),
            p.get("svm_rfe_gamma", b.get("svm_rfe_gamma", "scale")),
            parse_int(p.get("svm_rfe_degree", b.get("svm_rfe_degree", 3)),
                      name="svm_rfe_degree"),
            parse_int(p.get("svm_rfe_max_iter", b.get("svm_rfe_max_iter", 5000)),
                      name="svm_rfe_max_iter"),
        ),
        "/fs_regularization_compare": lambda p, b: fs_regularization_compare(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "regression")),
            parse_float(p.get("alpha_min", b.get("alpha_min", 1e-4)), name="alpha_min"),
            parse_float(p.get("alpha_max", b.get("alpha_max", 10.0)), name="alpha_max"),
            parse_int(p.get("alpha_n", b.get("alpha_n", 30)), name="alpha_n"),
            parse_float(p.get("l1_ratio", b.get("l1_ratio", 0.5)), name="l1_ratio"),
            parse_int(p.get("cv_folds", b.get("cv_folds", 5)), name="cv_folds"),
            parse_float(p.get("test_size", b.get("test_size", 0.25)), name="test_size"),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("standardize", b.get("standardize", True))),
            parse_bool(p.get("plot", b.get("plot", True))),
        ),
        "/fs_elasticnet": lambda p, b: fs_elasticnet(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            parse_int(p.get("cv_folds", b.get("cv_folds", 5)), name="cv_folds"),
            parse_float(p.get("alpha_min", b.get("alpha_min", 0.001)),
                        name="alpha_min"),
            parse_float(p.get("alpha_max", b.get("alpha_max", 10.0)),
                        name="alpha_max"),
            parse_int(p.get("alpha_n", b.get("alpha_n", 20)), name="alpha_n"),
            parse_float(p.get("l1_ratio", b.get("l1_ratio", 0.5)),
                        name="l1_ratio"),
            _opt_float(p.get("top_k", b.get("top_k")), "top_k"),
            p.get("feature_columns", b.get("feature_columns")),
            p.get("id_columns", b.get("id_columns")),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
        ),
        "/fs_svm_rfe": lambda p, b: fs_svm_rfe(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            p.get("kernel", b.get("kernel", "linear")),
            _opt_int(p.get("n_features_to_select",
                           b.get("n_features_to_select")), "n_features_to_select"),
            parse_float(p.get("step", b.get("step", 1)), name="step"),
            _opt_float(p.get("top_k", b.get("top_k")), "top_k"),
            parse_float(p.get("C", b.get("C", 1.0)), name="C"),
            parse_int(p.get("cv", b.get("cv", 5)), name="cv"),
            parse_float(p.get("c_min", b.get("c_min", 0.01)), name="c_min"),
            _opt_float(p.get("c_max", b.get("c_max")), "c_max"),
            parse_int(p.get("c_n", b.get("c_n", 6)), name="c_n"),
            p.get("class_weight", b.get("class_weight")),
            p.get("scorer", b.get("scorer")),
            p.get("gamma", b.get("gamma", "scale")),
            parse_int(p.get("degree", b.get("degree", 3)), name="degree"),
            parse_int(p.get("min_features_to_select",
                            b.get("min_features_to_select", 1)),
                      name="min_features_to_select"),
            parse_int(p.get("max_iter", b.get("max_iter", 5000)),
                      name="max_iter"),
            p.get("feature_columns", b.get("feature_columns")),
            p.get("id_columns", b.get("id_columns")),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
        ),
        "/fs_rf": lambda p, b: fs_rf(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            p.get("importance_type", b.get("importance_type", "gini")),
            parse_int(p.get("n_estimators", b.get("n_estimators", 300)),
                      name="n_estimators"),
            _opt_float(p.get("top_k", b.get("top_k")), "top_k"),
            p.get("class_weight", b.get("class_weight")),
            (None if (p.get("max_depth", b.get("max_depth")) in (None, "None", ""))
             else parse_int(p.get("max_depth", b.get("max_depth")), name="max_depth")),
            parse_int(p.get("min_samples_leaf", b.get("min_samples_leaf", 1)),
                      name="min_samples_leaf"),
            p.get("max_features", b.get("max_features", "sqrt")),
            parse_int(p.get("n_repeats", b.get("n_repeats", 5)), name="n_repeats"),
            p.get("feature_columns", b.get("feature_columns")),
            p.get("id_columns", b.get("id_columns")),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
        ),
        "/fs_xgboost": lambda p, b: fs_xgboost(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            p.get("importance_type", b.get("importance_type", "gain")),
            parse_int(p.get("n_estimators", b.get("n_estimators", 300)),
                      name="n_estimators"),
            parse_int(p.get("max_depth", b.get("max_depth", 4)), name="max_depth"),
            parse_float(p.get("learning_rate", b.get("learning_rate", 0.1)),
                        name="learning_rate"),
            parse_float(p.get("subsample", b.get("subsample", 0.9)),
                        name="subsample"),
            _opt_float(p.get("top_k", b.get("top_k")), "top_k"),
            p.get("class_weight", b.get("class_weight")),
            parse_float(p.get("reg_lambda", b.get("reg_lambda", 1.0)),
                        name="reg_lambda"),
            parse_float(p.get("reg_alpha", b.get("reg_alpha", 0.0)),
                        name="reg_alpha"),
            parse_float(p.get("colsample_bytree", b.get("colsample_bytree", 1.0)),
                        name="colsample_bytree"),
            parse_float(p.get("min_child_weight", b.get("min_child_weight", 1.0)),
                        name="min_child_weight"),
            parse_float(p.get("gamma", b.get("gamma", 0.0)), name="gamma"),
            p.get("feature_columns", b.get("feature_columns")),
            p.get("id_columns", b.get("id_columns")),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
        ),
        "/fs_boruta": lambda p, b: fs_boruta(
            p.get("X_path", b.get("X_path")),
            p.get("out_dir", b.get("out_dir")),
            p.get("y_path", b.get("y_path")),
            p.get("target_col", b.get("target_col")),
            p.get("task", b.get("task", "classification")),
            parse_int(p.get("n_estimators", b.get("n_estimators", 300)),
                      name="n_estimators"),
            (None if (p.get("max_depth", b.get("max_depth")) in (None, "None", ""))
             else parse_int(p.get("max_depth", b.get("max_depth")), name="max_depth")),
            parse_int(p.get("perc", b.get("perc", 100)), name="perc"),
            parse_float(p.get("alpha", b.get("alpha", 0.05)), name="alpha"),
            parse_int(p.get("max_iter", b.get("max_iter", 100)), name="max_iter"),
            p.get("class_weight", b.get("class_weight")),
            _opt_float(p.get("top_k", b.get("top_k")), "top_k"),
            p.get("feature_columns", b.get("feature_columns")),
            p.get("id_columns", b.get("id_columns")),
            parse_int(p.get("random_state", b.get("random_state", 1412)),
                      name="random_state"),
            parse_bool(p.get("plot", b.get("plot", True))),
            parse_bool(p.get("standardize", b.get("standardize", True))),
        ),
    }


if __name__ == "__main__":
    from utils.env import skill_bootstrap
    from utils.http_server import SkillServer
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    SkillServer(register, http_routes, mcp_name="feature-selection",
                default_port=8761).run()
