"""Training pipeline for ``traditional-ml-trainer``.

Consumes a *preprocessed* local training task (already imputed + feature
engineered + train/test-split by upstream skills such as ``data-quality`` /
``feature-generation``) and trains a selection of classical ML models with
built-in randomized hyperparameter search.

The built-in search spaces live in ``model_parameters.py`` (loaded here under a
collision-safe unique module name so multiple servers can coexist in one
gateway process). This module contains only the pipeline: load task → build
preprocessor → fit searchers → evaluate → persist artifacts.

Outputs are written so the three viz skills can consume them directly:
  * ``model-evaluation-viz``   ← ``<model>.joblib`` + ``X_test.csv`` + ``y_test.csv``
  * ``shap-interpretation-viz``← ``<model>.joblib`` + ``X_test.csv``
  * ``training-history-viz``   ← ``metrics.csv``
"""

from __future__ import annotations

import importlib.util as _ilu
import json
import hashlib
import sys
import warnings
from pathlib import Path

# lgbm emits a benign "X does not have valid feature names" warning because the
# preprocessed feature matrix is a numpy array (no column names) while the
# estimator was fit through a ColumnTransformer; the warning is noise, not an error.
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import clone

# ── Load the built-in parameter registry under a unique module name ──
# (mirrors utils/plot.load_local_plotting: avoids sys.modules collisions when
#  several skill servers are imported in the same gateway process)
_SKILL_DIR = Path(__file__).resolve().parent
# ★ Put this directory on sys.path so joblib/loky WORKER processes can resolve
# the alias below. Executing a spec only populates sys.modules, and sys.modules is
# NOT inherited by a spawned worker -- sys.path is. Without this, every estimator
# defined in model_parameters.py (WeightedVotingClassifier/Regressor,
# _IndexedGroupCV) fails to un-serialize inside a worker with
# "ModuleNotFoundError: No module named 'model_parameters_traditional_ml_trainer'",
# which is why ``vote``/``stack`` had to be pinned to n_jobs=1 while the six
# single models ran at n_jobs=N_JOBS. The sibling shim module
# ``model_parameters_traditional_ml_trainer.py`` is what the worker's plain import
# then finds. Appended as a fallback, so it cannot shadow an installed package.
if str(_SKILL_DIR) not in sys.path:
    sys.path.append(str(_SKILL_DIR))
_MP_NAME = f"model_parameters_{_SKILL_DIR.name.replace('-', '_')}"
_MP_SPEC = _ilu.spec_from_file_location(_MP_NAME, str(_SKILL_DIR / "model_parameters.py"))
model_parameters = _ilu.module_from_spec(_MP_SPEC)
_MP_SPEC.loader.exec_module(model_parameters)
# Register under the unique name so pickle can resolve classes defined in this
# module. Executing a spec does NOT put the module in sys.modules, and pickle
# resolves a class by ``sys.modules[cls.__module__]`` — without this, every
# estimator defined here (WeightedVotingClassifier/Regressor, _IndexedGroupCV)
# raises PicklingError as soon as a searcher runs with n_jobs != 1. The name is
# skill-scoped, so this cannot collide with another server's registry.
sys.modules.setdefault(_MP_NAME, model_parameters)

# Re-export the bits core needs
create_searchers = model_parameters.create_searchers

DEFAULT_OUT_DIR = "output/models"
SUPPORTED_MODELS = ["rf", "ert", "svm", "gbdt", "xgb", "lgb", "vote", "stack"]


# ════════════════════════════════════════════════════════════════════
#  Task loading
# ════════════════════════════════════════════════════════════════════

def load_task_dir(task_dir: str) -> dict:
    """Load a local training task produced by an upstream pipeline.

    Expected layout (see skills/traditional-ml-trainer/references/input-output.md):
        task.json            {task_group, task_name, task_type, target_col,
                              numeric_feature_names, categorical_feature_names}
        X_train.csv X_test.csv y_train.csv y_test.csv

    Returns a dict with parsed metadata and DataFrames/Series.
    """
    task_dir = Path(task_dir)
    task_json = task_dir / "task.json"
    if not task_json.exists():
        raise FileNotFoundError(f"task.json not found in {task_dir}")

    with open(task_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    task_type = meta.get("task_type")
    if task_type not in ("regression", "classification"):
        raise ValueError(f"task_type must be 'regression'|'classification', got {task_type!r}")

    def _read_csv(name: str) -> pd.DataFrame:
        p = task_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Required task file missing: {p}")
        return pd.read_csv(p)

    X_train = _read_csv("X_train.csv")
    X_test = _read_csv("X_test.csv")
    y_train = pd.read_csv(task_dir / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(task_dir / "y_test.csv").iloc[:, 0]

    meta["numeric_feature_names"] = list(meta.get("numeric_feature_names") or [])
    meta["categorical_feature_names"] = list(meta.get("categorical_feature_names") or [])

    return {
        "meta": meta,
        "task_type": task_type,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric_feature_names": meta["numeric_feature_names"],
        "categorical_feature_names": meta["categorical_feature_names"],
    }


# ════════════════════════════════════════════════════════════════════
#  Preprocessing (faithful subset of pna.create_preprocessor; k="all")
# ════════════════════════════════════════════════════════════════════

def build_preprocessor(numeric_feature_names: list[str], categorical_feature_names: list[str]):
    """Build a fixed (non-searched) preprocessing Pipeline.

    numeric  → StandardScaler
    categorical → OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    then VarianceThreshold(0.0) to drop constant columns.

    The search spaces in ``model_parameters`` operate on the transformed space.
    """
    transformers = []
    if numeric_feature_names:
        transformers.append(("numeric", Pipeline([("scaler", StandardScaler())]), numeric_feature_names))
    if categorical_feature_names:
        transformers.append((
            "categorical",
            Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
            categorical_feature_names,
        ))
    if not transformers:
        raise ValueError(
            "Both numeric_feature_names and categorical_feature_names are empty — "
            "cannot build a preprocessor."
        )
    pre = ColumnTransformer(transformers=transformers, remainder="passthrough")
    return Pipeline([("preprocessor", pre), ("variance_threshold", VarianceThreshold(threshold=0.0))])


# ════════════════════════════════════════════════════════════════════
#  Metrics (ported from pna)
# ════════════════════════════════════════════════════════════════════

def calculate_regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def calculate_classification_metrics(y_real, y_pred, y_pred_proba=None, average_method: str = "macro") -> dict:
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)
    if average_method not in ("macro", "micro", "weighted"):
        raise ValueError("average_method must be macro|micro|weighted")
    metrics = {
        "accuracy": float(accuracy_score(y_real, y_pred)),
        f"precision_{average_method}": float(precision_score(y_real, y_pred, average=average_method, zero_division=0)),
        f"recall_{average_method}": float(recall_score(y_real, y_pred, average=average_method, zero_division=0)),
        f"f1_{average_method}": float(f1_score(y_real, y_pred, average=average_method, zero_division=0)),
    }
    if y_pred_proba is not None and len(np.unique(y_real)) > 1:
        try:
            n_classes = len(np.unique(y_real))
            if n_classes > 2:
                metrics["auc_macro"] = float(roc_auc_score(y_real, y_pred_proba, multi_class="ovr", average="macro"))
                metrics["auc_micro"] = float(roc_auc_score(y_real, y_pred_proba, multi_class="ovr", average="micro"))
                metrics["auc_weighted"] = float(roc_auc_score(y_real, y_pred_proba, multi_class="ovr", average="weighted"))
            else:
                y_score = y_pred_proba[:, 1] if y_pred_proba.shape[1] == 2 else y_pred_proba[:, 0]
                metrics["auc"] = float(roc_auc_score(y_real, y_score))
        except Exception as e:  # pragma: no cover - defensive
            metrics["auc_error"] = str(e)
    return metrics


# ════════════════════════════════════════════════════════════════════
#  Training
# ════════════════════════════════════════════════════════════════════

def _best_metric_key(task_type: str, average_method: str) -> str:
    return "r2" if task_type == "regression" else f"f1_{average_method}"


# ════════════════════════════════════════════════════════════════════
#  HPO trace persistence
# ════════════════════════════════════════════════════════════════════

def _extract_sklearn_trace(searcher) -> list[dict]:
    """Extract iteration-level trace from a fitted sklearn-compatible searcher
    (GridSearchCV / RandomizedSearchCV / HalvingGridSearchCV / BayesSearchCV).
    """
    cv = searcher.cv_results_
    rows = []
    for i in range(len(cv["params"])):
        row = {
            "trial": i,
            "cv_score_mean": _safe_float(cv["mean_test_score"][i]),
            "cv_score_std": _safe_float(cv.get("std_test_score", [None] * len(cv["params"]))[i]),
            "params_json": json.dumps(cv["params"][i], ensure_ascii=False),
        }
        if "mean_fit_time" in cv:
            row["fit_time_s"] = _safe_float(cv["mean_fit_time"][i])
        if "n_resources" in cv:
            row["n_resources"] = _safe_float(cv["n_resources"][i])
        rows.append(row)
    return rows


def _extract_optuna_trace(searcher) -> list[dict]:
    """Extract trial-level trace from an OptunaSearchCV wrapper."""
    study = searcher.study_
    rows = []
    for t in study.trials:
        row = {
            "trial": t.number,
            "cv_score_mean": _safe_float(t.value),
            "cv_score_std": None,
            "params_json": json.dumps(t.params, ensure_ascii=False),
        }
        if t.datetime_start and t.datetime_complete:
            row["fit_time_s"] = (t.datetime_complete - t.datetime_start).total_seconds()
        rows.append(row)
    return rows


def _extract_hpo_trace(searcher, search_type: str) -> list[dict]:
    """Return a unified iteration-level HPO trace for the fitted searcher."""
    if search_type == "optuna":
        return _extract_optuna_trace(searcher)
    return _extract_sklearn_trace(searcher)


def _safe_float(v):
    """Convert to float, returning None for NaN / None."""
    if v is None:
        return None
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _fit_searcher(searcher, X_train, y_train, groups=None):
    """Fit a searcher.

    Group labels are NOT forwarded here: ``create_searchers`` bakes them into the
    CV object itself (``GroupAwareCV``), so every searcher — including
    ``OptunaSearchCV``, whose ``fit`` accepts no ``groups`` argument — gets
    group-disjoint folds without the caller doing anything.
    """
    return searcher.fit(X_train, y_train)


def _safe_predict_proba(estimator, X, is_classification: bool):
    """``predict_proba`` when available, else ``None``.

    Hard-voting ensembles and some other estimators expose only ``predict``.
    ``calculate_classification_metrics`` already tolerates ``y_pred_proba=None``
    (AUC is then simply omitted), so degrade instead of raising AttributeError.
    """
    if not is_classification or not hasattr(estimator, "predict_proba"):
        return None
    return estimator.predict_proba(X)


def train_models(task_type: str, searchers, X_train, X_test, y_train, y_test,
                 average_method: str = "macro", groups=None):
    """Fit each searcher (already on the preprocessed feature space) and evaluate.

    Returns a list of result dicts (sorted best-first by r2 / f1_macro).
    """
    is_classification = task_type == "classification"
    results = []
    for name, searcher in searchers:
        searcher = clone(searcher)
        _fit_searcher(searcher, X_train, y_train, groups)
        best_estimator = searcher.best_estimator_

        y_pred = best_estimator.predict(X_test)
        y_pred_proba = _safe_predict_proba(best_estimator, X_test, is_classification)
        if is_classification:
            metrics = calculate_classification_metrics(y_test, y_pred, y_pred_proba, average_method)
        else:
            metrics = calculate_regression_metrics(y_test, y_pred)

        results.append({
            "name": name,
            "estimator": best_estimator,
            "parameters": searcher.best_params_,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "metrics": metrics,
        })

    sort_key = _best_metric_key(task_type, average_method)
    valid = [r for r in results if sort_key in r["metrics"]]
    if valid:
        valid.sort(key=lambda x: x["metrics"][sort_key], reverse=True)
        results = valid + [r for r in results if r not in valid]
    return results


def _sanitize_path_name(name: str) -> str:
    """Replace characters that break filesystem paths (e.g. ``/`` in units like
    "log of binding constant(L/mol)" → nested dirs on Windows)."""
    return name.replace("/", "_per_")


def _load_groups_train(task_dir, X_train):
    """Optional per-row group labels used to make the inner HPO CV group-aware.

    A task dir may ship an extra ``groups_train.csv`` (single column, one label
    per ``X_train`` row). When present, ``create_cv`` keeps each group inside a
    single HPO fold so hyperparameter selection stops straddling group
    boundaries. The file is optional and purely additive: when it is absent the
    behaviour, the cache hash and the results are byte-identical to before.
    """
    p = Path(task_dir) / "groups_train.csv"
    if not p.exists():
        return None
    g = pd.read_csv(p).iloc[:, 0]
    if len(g) != len(X_train):
        raise ValueError(
            f"groups_train.csv has {len(g)} rows but X_train has {len(X_train)} rows "
            f"in {task_dir}")
    return g.to_numpy()


def _groups_fingerprint(groups) -> str:
    """Short stable digest of a group-label array (``""`` when absent).

    Folded into the cache hash so a group-aware run can never silently reuse a
    model that was tuned with a group-blind CV under the same task name.
    """
    if groups is None:
        return ""
    h = hashlib.md5()
    h.update(",".join(map(str, groups)).encode("utf-8"))
    return h.hexdigest()[:8]


def _features_hash(feat_names, target_col: str, task_type: str, search_strategy: str = "random",
                  random_state=None, extra: str = "") -> str:
    """Stable hash of the feature set + target + task type + HPO strategy
    (mirrors pna's md5(sorted(columns)+[y])). Identical inputs reuse the cached
    model.

    ``search_strategy`` is folded in so different HPO strategies get SEPARATE
    cache dirs. ``random_state`` is folded in so a different seed gets a fresh
    cache dir (and is therefore retrained) instead of silently reusing a model
    trained under another seed. ``grid`` is deterministic w.r.t. the seed, so a
    constant ``"grid"`` key is folded instead — changing the seed must NOT
    invalidate a grid result.
    """
    h = hashlib.md5()
    for n in sorted(feat_names):
        h.update(n.encode("utf-8"))
    h.update(target_col.encode("utf-8"))
    h.update(task_type.encode("utf-8"))
    h.update(search_strategy.encode("utf-8"))
    if random_state is not None:
        seed_key = "grid" if search_strategy == "grid" else str(int(random_state))
        h.update(b"|rs=")
        h.update(seed_key.encode("utf-8"))
    if extra:
        # Only group-aware runs append this, so every pre-existing cache hash
        # stays byte-identical and legacy caches keep hitting.
        h.update(b"|x=")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()[:16]


def train_one_cached(name, searcher, X_train, X_test, y_train, y_test,
                     task_type, average_method, search_type, cache_dir,
                     random_state=model_parameters.RANDOM_STATE, legacy_cache_dir=None,
                     groups=None) -> dict:
    """Train one model, or load it from ``cache_dir/<features_hash>/<name>/`` if present.

    ``cache_dir`` is keyed on features + target + task type + HPO strategy +
    random seed, so an identical strategy is skipped (``_cache_hit`` True) and a
    different seed retrains. ``legacy_cache_dir`` points at the pre-seed-key
    cache location (seed-less hash); when the requested seed equals the default
    we transparently reuse + migrate those already-computed models so an upgrade
    does not force a full recompute.

    Cache files: ``model.joblib`` + ``metrics.csv`` + ``parameters.csv`` + ``hpo_trace.csv``.
    Returns a result dict (same shape as train_models entries) plus a ``_cache_hit`` flag.
    """
    is_classification = task_type == "classification"
    cdir = Path(cache_dir) / name
    mpath = cdir / "model.joblib"
    mcsv = cdir / "metrics.csv"
    pcsv = cdir / "parameters.csv"
    tpath = cdir / "hpo_trace.csv"

    def _load(src: Path):
        estimator = joblib.load(src / "model.joblib")
        metrics = json.loads((src / "metrics.csv").read_text(encoding="utf-8"))
        params = json.loads((src / "parameters.csv").read_text(encoding="utf-8")) \
            if (src / "parameters.csv").exists() else {}
        trace = pd.read_csv(src / "hpo_trace.csv").to_dict("records") \
            if (src / "hpo_trace.csv").exists() else []
        return estimator, metrics, params, trace

    # 1) new seed-aware cache hit -> skip training entirely
    if mpath.exists() and mcsv.exists():
        estimator, metrics, params, trace = _load(cdir)
        return {
            "name": name, "estimator": estimator, "parameters": params,
            "predictions": estimator.predict(X_test),
            "probabilities": _safe_predict_proba(estimator, X_test, is_classification),
            "metrics": metrics, "hpo_trace": trace, "_cache_hit": True,
        }

    # 2) legacy (pre-seed-key) cache -> reuse only when the seed matches the default,
    #    then migrate into the new seed-aware dir so later runs hit the new key.
    ldir = Path(legacy_cache_dir) / name if legacy_cache_dir else None
    if (ldir is not None and (ldir / "model.joblib").exists()
            and (ldir / "metrics.csv").exists()
            and int(random_state) == model_parameters.RANDOM_STATE):
        estimator, metrics, params, trace = _load(ldir)
        cdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, mpath)
        mcsv.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        pcsv.write_text(json.dumps(params, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(trace).to_csv(tpath, index=False)
        return {
            "name": name, "estimator": estimator, "parameters": params,
            "predictions": estimator.predict(X_test),
            "probabilities": _safe_predict_proba(estimator, X_test, is_classification),
            "metrics": metrics, "hpo_trace": trace, "_cache_hit": True,
        }

    # 3) genuine miss -> train fresh (into the seed-aware dir)
    searcher = clone(searcher)
    _fit_searcher(searcher, X_train, y_train, groups)
    best_estimator = searcher.best_estimator_
    y_pred = best_estimator.predict(X_test)
    y_pred_proba = _safe_predict_proba(best_estimator, X_test, is_classification)
    metrics = (calculate_classification_metrics(y_test, y_pred, y_pred_proba, average_method)
               if is_classification else calculate_regression_metrics(y_test, y_pred))

    cdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, mpath)
    mcsv.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    pcsv.write_text(json.dumps(searcher.best_params_, ensure_ascii=False), encoding="utf-8")
    trace = _extract_hpo_trace(searcher, search_type)
    pd.DataFrame(trace).to_csv(tpath, index=False)
    return {
        "name": name, "estimator": best_estimator, "parameters": searcher.best_params_,
        "predictions": y_pred, "probabilities": y_pred_proba,
        "metrics": metrics, "hpo_trace": trace, "_cache_hit": False,
    }


def train_task(task_dir: str, out_dir: str = DEFAULT_OUT_DIR, model_names: list[str] | str = "all",
               average_method: str = "macro", search_strategy: str = "random",
               subdir: str | None = None, n_jobs: int | None = None, save: bool = True,
               random_state: int = model_parameters.RANDOM_STATE,
               component_params: dict | None = None) -> dict:
    """Train the requested models on a local task and persist artifacts.

    Args:
        task_dir: directory with task.json + X/y train/test CSVs.
        out_dir: base output dir; artifacts go to ``<out_dir>/<task_name>/``.
        model_names: list of model keys, or ``"all"`` for the 6 MVP models.
        average_method: classification averaging for the best-model sort key.
        search_strategy: HPO strategy — one of ``random`` / ``grid`` (exhaustive
            cheap baseline) / ``halving`` / ``bayes`` / ``optuna`` (heuristics).
        subdir: optional sub-folder under ``<task_name>/`` (e.g. an HPO strategy
            name). When set, artifacts go to ``<out_dir>/<task_name>/<subdir>/``
            so multiple HPO strategies for the same task do not overwrite each
            other. Defaults to None (original layout) — fully backward compatible.
        save: write artifacts to disk (when False, only returns results).
        component_params: optional ``{base_model: params}`` mapping forwarded to
            ``create_estimator`` so ``vote`` or ``stack`` can be built over
            already-tuned bases. Ignored by every other model.

    An optional ``groups_train.csv`` next to ``X_train.csv`` (one group label per
    row) switches the inner HPO CV to a group-aware splitter; see
    ``_load_groups_train``. For ``stack`` it additionally makes the internal
    meta-feature CV group-disjoint, which is essential: otherwise each base
    predicts on rows from papers it was trained on and the meta-learner learns
    from those contaminated features.

    Returns a summary dict (task metadata, per-model metrics, best model, paths).
    """
    if model_names == "all" or model_names is None:
        model_names = list(SUPPORTED_MODELS)
    if isinstance(model_names, str):
        model_names = [m.strip() for m in model_names.split(",") if m.strip()]
    unknown = [m for m in model_names if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"Unsupported model(s): {unknown}. Supported: {SUPPORTED_MODELS}")
    if search_strategy not in model_parameters.SEARCH_STRATEGIES:
        raise ValueError(
            f"Unsupported search_strategy '{search_strategy}'. "
            f"Supported: {list(model_parameters.SEARCH_STRATEGIES)}")

    task = load_task_dir(task_dir)
    task_type = task["task_type"]
    meta = task["meta"]
    # Optional group labels -> group-aware inner-HPO CV (see _load_groups_train).
    groups_train = _load_groups_train(task_dir, task["X_train"])
    task_name = _sanitize_path_name(meta.get("task_name", Path(task_dir).name))

    preprocessor = build_preprocessor(task["numeric_feature_names"], task["categorical_feature_names"])
    X_train_p = preprocessor.fit_transform(task["X_train"])
    X_test_p = preprocessor.transform(task["X_test"])
    y_train = task["y_train"]
    y_test = task["y_test"]
    feat_names = list(preprocessor.get_feature_names_out())

    # A second view of the SAME numbers, wrapped so each row keeps its identity.
    # ``stack`` builds its meta-features with an internal CV that must stay
    # group-disjoint, and the only thing that survives the searcher's row
    # subsetting is a pandas Index (``_safe_indexing`` preserves it -- a numpy
    # array does not). Only the container differs; the values, order and column
    # names are identical, so every other model is unaffected. Kept separate from
    # X_train_p/X_test_p so the artifact-writing paths below are untouched.
    X_train_fit = pd.DataFrame(X_train_p, index=task["X_train"].index,
                               columns=feat_names)
    X_test_fit = pd.DataFrame(X_test_p, index=task["X_test"].index,
                              columns=feat_names)

    # Feature-set fingerprint → reuse cached models when the strategy is unchanged.
    # The key folds features + target + task type + HPO strategy + random seed, so
    # an identical strategy is skipped and a different seed/feature/target/HPO is retrained.
    target_col = meta.get("target_col", "y")
    fhash = _features_hash(feat_names, target_col, task_type, search_strategy, random_state,
                           extra=_groups_fingerprint(groups_train))
    # Legacy (pre-seed-key) fingerprint — seed-less. Used only to migrate already
    # computed models on first access so an upgrade does not force a full recompute.
    legacy_hash = _features_hash(feat_names, target_col, task_type, search_strategy)
    _task_root = Path(out_dir) / task_name / (subdir or "")
    cache_root = _task_root / "cache" / fhash
    legacy_cache_root = _task_root / "cache" / legacy_hash

    searchers = create_searchers(model_names, task_type, search_strategy, n_jobs=n_jobs,
                                 random_state=random_state,
                                 component_params=component_params, groups=groups_train)
    results = []
    for name, searcher in searchers:
        results.append(train_one_cached(
            name, searcher, X_train_fit, X_test_fit, y_train, y_test,
            task_type, average_method, search_strategy, cache_root,
            random_state=random_state, legacy_cache_dir=legacy_cache_root,
            groups=groups_train))
    cache_hits = sum(1 for r in results if r.get("_cache_hit"))

    # Persist
    out_root = _task_root
    if save:
        out_root.mkdir(parents=True, exist_ok=True)
        models_dir = out_root / "models"
        data_dir = out_root / "data"
        best_dir = out_root / "best"
        models_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        best_dir.mkdir(parents=True, exist_ok=True)

        # Preprocessed train/test splits (numeric matrix the estimators expect)
        pd.DataFrame(X_train_p, columns=_feature_names(X_train_p, preprocessor)).to_csv(data_dir / "X_train.csv", index=False)
        pd.DataFrame(X_test_p, columns=_feature_names(X_test_p, preprocessor)).to_csv(data_dir / "X_test.csv", index=False)
        y_train.to_frame(name=meta.get("target_col", "y")).to_csv(data_dir / "y_train.csv", index=False)
        y_test.to_frame(name=meta.get("target_col", "y")).to_csv(data_dir / "y_test.csv", index=False)

        # Per-model estimators (post-preprocessing space)
        per_model = {}
        for r in results:
            joblib.dump(r["estimator"], models_dir / f"{r['name']}.joblib")
            trace_df = pd.DataFrame(r["hpo_trace"])
            trace_df.to_csv(models_dir / f"{r['name']}_hpo_trace.csv", index=False)
            per_model[r["name"]] = {
                "metrics": r["metrics"],
                "parameters": r["parameters"],
                "n_evaluations": len(r["hpo_trace"]),
            }

        # Full pipeline (preprocessor + best estimator) for raw-data inference
        # Pick the true best model by the optimization metric, not results[0].
        best_r = max(results, key=lambda r: r["metrics"].get(_best_metric_key(task_type, average_method), float("-inf")))
        pipeline = Pipeline([("preprocessor", preprocessor), ("estimator", best_r["estimator"])])

        # results.json
        results_doc = {
            "task_group": meta.get("task_group"),
            "task_name": task_name,
            "task_type": task_type,
            "target_col": meta.get("target_col"),
            "average_method": average_method,
            "search_strategy": search_strategy,
            "n_features_preprocessed": int(X_train_p.shape[1]),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "models": per_model,
            "best_model": best_r["name"],
            "best_metric": best_r["metrics"].get(_best_metric_key(task_type, average_method)),
        }
        with open(out_root / "results.json", "w", encoding="utf-8") as f:
            json.dump(results_doc, f, ensure_ascii=False, indent=2)

        # metrics.csv (training-history-viz compatible)
        _write_metrics_csv(results, X_train_p.shape[1], out_root / "metrics.csv", task_type)

        # best/ — global best model materialized for direct viz consumption
        joblib.dump(preprocessor, best_dir / "preprocessor.joblib")
        joblib.dump(pipeline, best_dir / "pipeline.joblib")
        joblib.dump(best_r["estimator"], best_dir / "model.joblib")
        pd.DataFrame(X_test_p, columns=_feature_names(X_test_p, preprocessor)).to_csv(best_dir / "X_test.csv", index=False)
        y_test.to_frame(name=meta.get("target_col", "y")).to_csv(best_dir / "y_test.csv", index=False)

        # Echo input task metadata (annotated)
        echo = dict(meta)
        echo["_status"] = "trained"
        echo["_out_dir"] = str(out_root)
        with open(out_root / "task.json", "w", encoding="utf-8") as f:
            json.dump(echo, f, ensure_ascii=False, indent=2)

    best_r = max(results, key=lambda r: r["metrics"].get(_best_metric_key(task_type, average_method), float("-inf")))
    summary = {
        "task_name": task_name,
        "task_type": task_type,
        "task_dir": str(task_dir),
        "out_dir": str(out_root),
        "models_trained": [r["name"] for r in results],
        "best_model": best_r["name"],
        "best_metric": best_r["metrics"].get(_best_metric_key(task_type, average_method)),
        "metrics": {r["name"]: r["metrics"] for r in results},
        "n_features_preprocessed": int(X_train_p.shape[1]),
        "features_hash": fhash,
        "random_state": random_state,
        "cache_hits": cache_hits,
        "cache_misses": len(results) - cache_hits,
    }
    return summary


def _feature_names(X, preprocessor) -> list[str]:
    """Best-effort column names for the preprocessed matrix (length-safe)."""
    n = int(X.shape[1])
    try:
        names = list(preprocessor.get_feature_names_out())
        if len(names) == n:
            return names
    except Exception:
        pass
    return [f"f{i}" for i in range(n)]


def _write_metrics_csv(results, n_features: int, path: Path, task_type: str) -> None:
    rows = []
    for r in results:
        row = {"model": r["name"], "step": 1, "n_features": n_features}
        row.update(r["metrics"])
        rows.append(row)
    df = pd.DataFrame(rows)
    # Ensure a stable column order: identifiers first, metrics (reg/class) next
    lead = ["model", "step", "n_features"]
    metric_cols = [c for c in df.columns if c not in lead]
    df = df[lead + metric_cols]
    df.to_csv(path, index=False)


# ════════════════════════════════════════════════════════════════════
#  Discovery / results helpers
# ════════════════════════════════════════════════════════════════════

def list_tasks(tasks_root: str) -> list[dict]:
    """List every task under ``tasks_root`` that contains a ``task.json``.

    Returns a list of summaries (one per task dir) for the agent to choose from.
    """
    root = Path(tasks_root)
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        tj = d / "task.json"
        if not tj.exists():
            continue
        with open(tj, "r", encoding="utf-8") as f:
            meta = json.load(f)
        out.append({
            "task_dir": str(d),
            "task_name": meta.get("task_name", d.name),
            "task_group": meta.get("task_group"),
            "task_type": meta.get("task_type"),
            "target_col": meta.get("target_col"),
            "n_numeric": len(meta.get("numeric_feature_names") or []),
            "n_categorical": len(meta.get("categorical_feature_names") or []),
        })
    return out


def check_results(out_dir: str, task_name: str) -> dict:
    """Return the training summary for a previously-trained task."""
    res = Path(out_dir) / task_name / "results.json"
    if not res.exists():
        return {"error": f"No results for task '{task_name}' under {out_dir}"}
    with open(res, "r", encoding="utf-8") as f:
        return json.load(f)


def save_best_model(out_dir: str, task_name: str, model_name: str | None = None,
                    dest: str | None = None) -> dict:
    """Materialize the chosen (or auto-best) model into ``best/model.joblib``.

    Args:
        model_name: a specific model to promote; if None, uses the auto-selected
            best (by r2 / f1_macro).
        dest: optional explicit output path; defaults to
            ``<out_dir>/<task_name>/best/model.joblib``.
    """
    task_root = Path(out_dir) / task_name
    results_path = task_root / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"No results for task '{task_name}' under {out_dir}")

    with open(results_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    chosen = model_name or doc.get("best_model")
    if chosen not in doc.get("models", {}):
        raise ValueError(f"model_name '{chosen}' not found among trained models {list(doc['models'])}")

    src = task_root / "models" / f"{chosen}.joblib"
    if not src.exists():
        raise FileNotFoundError(f"Model artifact missing: {src}")

    target = Path(dest) if dest else (task_root / "best" / "model.joblib")
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(joblib.load(src), target)
    return {
        "task_name": task_name,
        "promoted_model": chosen,
        "best_model_path": str(target),
        "metrics": doc["models"][chosen],
    }
