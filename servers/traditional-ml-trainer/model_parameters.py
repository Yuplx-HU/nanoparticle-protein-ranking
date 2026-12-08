"""Built-in model hyperparameter search spaces for ``traditional-ml-trainer``.

for the MVP 6 models: ``rf``, ``ert``, ``svm``, ``gbdt``, ``xgb``, ``lgb``, plus
a ``vote`` ensemble (VotingClassifier / VotingRegressor) over those six.

Each ``*_parameters(task_type, search_type, random_state)`` returns a 3-tuple:

    (fixed_model_params, search_model_params, searcher_params)

where:

  * ``fixed_model_params``  — kwargs always passed to the estimator constructor.
  * ``search_model_params`` — **scipy.stats distributions** describing the search
    space. Consumed directly by ``random`` / ``bayes`` / ``optuna``; converted to
    a small explicit grid by ``grid`` / ``halving`` (see ``_build_explicit_grid``).
  * ``searcher_params``     — shared searcher config (``cv``, ``scoring``,
    ``refit``, ``n_jobs``, ``random_state``; plus ``n_iter`` for the sampling
    strategies).

IMPORTANT (design decision, 2026-07-14)
---------------------------------------
All ``search_model_params`` values are **scipy.stats distributions**
(``randint`` / ``uniform`` / ``loguniform``), NOT explicit ``np.arange`` /
``np.linspace`` lists. ``RandomizedSearchCV`` enumerates the full cartesian
product of every *explicit list* to compute its candidate grid size; with many
high-cardinality lists (e.g. xgb/lgb had ~10 of them) that product exceeds
2**31 and ``sample_without_replacement`` raises ``high is out of bounds for
int32``. Using distributions sidesteps enumeration entirely — sklearn samples
exactly ``n_iter`` candidates, one draw per distribution per candidate — and
keeps the search genuinely random. Categorical choices that cannot be a
distribution (``kernel``, ``class_weight``) are fixed to a sensible default
rather than enumerated.

These are **internal defaults**. The agent never sees or edits them at runtime —
it only selects which models to train. ``xgboost`` / ``lightgbm`` are imported
lazily inside ``create_estimator`` so merely importing this module does not pull
those (optional) heavy dependencies.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.stats import loguniform, randint, uniform

from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    VotingRegressor as _SkVotingRegressor,
    VotingClassifier as _SkVotingClassifier,
)
from sklearn.svm import SVR, SVC
from sklearn.model_selection import (
    StratifiedKFold, KFold,
    StratifiedGroupKFold, GroupKFold,
)
from sklearn.metrics import f1_score, mean_squared_error


# ── Built-in constants (internal; agent does not override these) ──
RANDOM_STATE = 1412
N_JOBS = 6
CV_SPLITS = 5
N_ITER_DEFAULT = 60          # gbdt / svm / xgb / lgb / random / bayes / optuna
N_ITER_TREE_BAG = 50         # rf / ert (informational; bagging is cheaper per-fit)

# Hyperparameter-search strategies exposed to the agent.
#   random  — RandomizedSearchCV (samples n_iter from the scipy dists)  [baseline-compat]
#   grid    — GridSearchCV over a SMALL explicit grid                    [EXHAUSTIVE BASELINE]
#   halving  — HalvingGridSearchCV (successive halving, zero extra deps) [heuristic-ish]
#   bayes   — OptunaSearchCV + torch-free GP sampler (Gaussian-process Bayes; sklearn GP)
#   optuna  — OptunaSearchCV (TPE sampler; needs optuna)
#   bohb    — OptunaSearchCV + HyperbandPruner (TPE + successive halving;
#             needs optuna, same resource model as halving)
# The trainer compares an exhaustive cheap baseline (grid) against heuristic
# strategies (halving/bayes/optuna/bohb) as required by the lab's HPO methodology.
SEARCH_STRATEGIES = ("random", "grid", "halving", "bayes", "optuna", "bohb")

# Grid-size caps so the BASELINE grid stays *small* (few combinations), as the
# methodology requires. grid = exhaustive-but-cheap; halving gets more initial
# candidates to successively eliminate.
# NOTE: GRID_MAX_COMBINATIONS must be small enough that the total number of
# CV fits (combos x folds) does not exhaust memory.  256 combos x 5 folds
# x 197 rows x ~100 trees each = >100k deep-tree fits can OOM on 16 GB
# machines.  Testing showed 160 fits is safe, 480 fits crashes.  Keep at 32.
GRID_MAX_COMBINATIONS = 32
HALVING_MAX_CANDIDATES = 128


# >>> Model Training Parameters >>>

def rf_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {
        "random_state": random_state,
        "bootstrap": True,
        "n_jobs": N_JOBS,
    }
    search_model_params = {
        "n_estimators": randint(50, 1201),
        "max_depth": randint(5, 41),
        "min_samples_split": randint(2, 31),
        "min_samples_leaf": randint(1, 21),
        "max_features": uniform(0.3, 0.7),
        "max_samples": uniform(0.5, 0.5),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def ert_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {
        "random_state": random_state,
        "bootstrap": True,
        "n_jobs": N_JOBS,
    }
    search_model_params = {
        "n_estimators": randint(50, 1201),
        "max_depth": randint(5, 41),
        "min_samples_split": randint(2, 31),
        "min_samples_leaf": randint(1, 21),
        "max_features": uniform(0.3, 0.7),
        "max_samples": uniform(0.5, 0.5),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def gbdt_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {
        "random_state": random_state,
    }
    search_model_params = {
        "n_estimators": randint(50, 1201),
        "max_depth": randint(2, 11),
        "min_samples_split": randint(2, 31),
        "min_samples_leaf": randint(1, 21),
        "subsample": uniform(0.4, 0.6),
        "max_features": uniform(0.3, 0.7),
        "learning_rate": loguniform(1e-4, 0.3),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def svm_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    # kernel is fixed to "rbf" (a categorical cannot be a scipy distribution
    # without enumeration, which re-introduces the int32 overflow). rbf is the
    # standard default; C and gamma are searched on log scales.
    fixed_model_params = {
        "kernel": "rbf",
        "max_iter": 10000,
        "cache_size": 1000,
    }
    if task_type == "classification":
        fixed_model_params["probability"] = True
        fixed_model_params["random_state"] = random_state
        fixed_model_params["decision_function_shape"] = "ovr"

    search_model_params = {
        "C": loguniform(1e-3, 1e3),
        "gamma": loguniform(1e-4, 1e1),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def xgb_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {
        "random_state": random_state,
        "verbosity": 0,
        "n_jobs": N_JOBS,
        "booster": "gbtree",
    }
    if task_type == "classification":
        fixed_model_params["eval_metric"] = "logloss"
    else:
        fixed_model_params["eval_metric"] = "rmse"

    search_model_params = {
        "n_estimators": randint(50, 1201),
        "max_depth": randint(2, 12),
        "learning_rate": loguniform(1e-4, 0.3),
        "subsample": uniform(0.4, 0.6),
        "colsample_bytree": uniform(0.4, 0.6),
        "gamma": uniform(0, 5),
        "min_child_weight": randint(1, 21),
        "reg_alpha": loguniform(1e-5, 1e2),
        "reg_lambda": loguniform(1e-5, 1e2),
        "max_leaves": randint(31, 128),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def lgb_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": N_JOBS,
        "boosting_type": "gbdt",
    }
    if task_type == "regression":
        fixed_model_params["metric"] = "rmse"

    search_model_params = {
        "n_estimators": randint(50, 1201),
        "num_leaves": randint(15, 128),
        "max_depth": randint(2, 12),
        "learning_rate": loguniform(1e-4, 0.3),
        "subsample": uniform(0.4, 0.6),
        "colsample_bytree": uniform(0.4, 0.6),
        "min_child_samples": randint(5, 51),
        "reg_alpha": loguniform(1e-5, 1e2),
        "reg_lambda": loguniform(1e-5, 1e2),
        "min_split_gain": uniform(0, 5),
        "bagging_freq": randint(0, 6),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params

def hgb_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """HistGradientBoosting：原生支持 NaN，不需要插补。"""
    fixed_model_params = {"random_state": random_state}
    search_model_params = {
        "learning_rate": loguniform(1e-3, 0.3),
        "max_iter": randint(50, 501),
        "max_leaf_nodes": randint(2, 32),
        "min_samples_leaf": randint(5, 51),
        "l2_regularization": loguniform(1e-8, 1e1),
        "max_bins": randint(32, 256),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def mlp_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """单隐层 MLP。347 对样本，隐层固定 64 单元，只搜正则与学习率。"""
    fixed_model_params = {
        "hidden_layer_sizes": (64,),
        "activation": "relu",
        "solver": "adam",
        "max_iter": 2000,
        "early_stopping": False,
        "random_state": random_state,
    }
    search_model_params = {
        "alpha": loguniform(1e-6, 1e1),
        "learning_rate_init": loguniform(1e-4, 1e-1),
        "batch_size": randint(16, 129),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def logreg_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """L2 逻辑回归：线性基线，系数可解释。"""
    fixed_model_params = {
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 5000,
        "random_state": random_state,
    }
    search_model_params = {"C": loguniform(1e-4, 1e3)}
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def knn_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {"weights": "distance", "n_jobs": 1}
    search_model_params = {
        "n_neighbors": randint(1, 31),
        "p": randint(1, 3),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def lda_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """LDA：shrinkage 用 lsqr 求解器下的显式收缩系数，避免小样本协方差奇异。"""
    fixed_model_params = {"solver": "lsqr"}
    search_model_params = {"shrinkage": uniform(0.01, 0.98)}
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def qda_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {}
    search_model_params = {"reg_param": loguniform(1e-6, 1e-1)}
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def gnb_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {}
    search_model_params = {"var_smoothing": loguniform(1e-12, 1e-1)}
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def gp_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """高斯过程分类：RBF + 白噪声，搜长度尺度与信号方差。"""
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3)) \
        + WhiteKernel(1e-3, (1e-8, 1e0))
    fixed_model_params = {"kernel": kernel, "n_jobs": 1}
    search_model_params = {
        "kernel__k1__k2__length_scale": loguniform(1e-2, 1e2),
        "kernel__k1__k1__constant_value": loguniform(1e-2, 1e2),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def ada_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    fixed_model_params = {"random_state": random_state}
    search_model_params = {
        "n_estimators": randint(20, 501),
        "learning_rate": loguniform(1e-3, 1.0),
    }
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


def lsvc_parameters(task_type: str, search_type: str, random_state: int = RANDOM_STATE):
    """线性 SVM：无概率，predict_pair 走 decision_function。"""
    fixed_model_params = {"max_iter": 20000, "dual": "auto", "random_state": random_state}
    search_model_params = {"C": loguniform(1e-4, 1e2)}
    searcher_params = _searcher_cfg(task_type, search_type)
    return fixed_model_params, search_model_params, searcher_params


# <<< Model Training Parameters <<<


# >>> Estimator / Searcher construction >>>

def _searcher_cfg(task_type: str, search_type: str = "random", n_jobs: int | None = None,
                  random_state: int = RANDOM_STATE) -> dict:
    """Common searcher config (cv, scoring, refit, n_jobs, ...).

    ``n_iter`` is added ONLY for the sampling-based strategies (random / bayes /
    optuna). ``grid`` / ``halving`` use explicit grids (no ``n_iter``) — passing
    ``n_iter`` to ``GridSearchCV`` / ``HalvingGridSearchCV`` would raise TypeError.
    """
    cfg = {
        "cv": create_cv(task_type, CV_SPLITS, random_state),
        "scoring": create_scorer(task_type),
        "refit": True,
        "n_jobs": N_JOBS if n_jobs is None else n_jobs,
        "verbose": 0,
        "random_state": random_state,
    }
    if search_type in ("random", "bayes", "optuna", "bohb"):
        cfg["n_iter"] = N_ITER_DEFAULT
    return cfg


def _default_meta_learner(task_type: str):
    """The meta-learner ``stack`` fits on the bases' out-of-fold predictions.

    Deliberately a simple, strongly-regularised linear model. The six bases
    already supply the modelling capacity; a high-capacity meta-learner fitted on
    only ~40-80 rows of meta-features would memorise the out-of-fold predictions
    instead of learning how to combine them. A linear meta-learner is also the
    standard choice in the stacking literature, and ``LogisticRegression`` exposes
    ``predict_proba`` -- which this project needs for AUC and for the axis ranking
    scores (the same requirement that forces ``voting="soft"``).
    """
    if task_type == "classification":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000)
    from sklearn.linear_model import Ridge
    return Ridge()


def create_estimator(task_type: str, model_type: str, **fixed_model_params):
    """Build a fitted-ready sklearn/xgb/lgb estimator (fixed params only).

    ``xgb`` / ``lgb`` are imported lazily so this module is importable without
    those optional dependencies installed.

    ``model_type == "vote"`` builds a VotingClassifier (classification: hard or
    soft) / VotingRegressor (regression: averaging) over the six MVP base models
    using each base's skill-default fixed params. It has no internal HPO - the
    trainer therefore treats it as a fixed (default-only) model.

    ``model_type == "stack"`` builds a StackingClassifier / StackingRegressor over
    the same six bases, adding a meta-learner fitted on their out-of-fold
    predictions. Its ``cv`` MUST be group-aware when group labels exist, otherwise
    the meta-features leak across papers -- see ``_IndexedGroupCV``.

    Optional ``component_params`` (dict of ``{base_model_name: param_dict}``)
    overrides the default fixed params of individual components, e.g. to build an
    ensemble over already-tuned base models. Honoured by both ``vote`` and
    ``stack``.
    """
    if model_type == "vote":
        comps = _build_ensemble_components(
            task_type,
            fixed_model_params.get("random_state", RANDOM_STATE),
            component_params=fixed_model_params.get("component_params"),
        )
        # Flat w_<component> weights (default 1.0 == plain equal-weight voting).
        wkw = {_weight_attr(n): fixed_model_params[_weight_attr(n)]
               for n in VOTE_COMPONENTS if _weight_attr(n) in fixed_model_params}
        if task_type == "classification":
            return WeightedVotingClassifier(
                estimators=comps,
                voting=fixed_model_params.get("voting", "soft"), **wkw)
        return WeightedVotingRegressor(estimators=comps, **wkw)
    if model_type == "stack":
        # ``stack`` uses scikit-learn's own StackingClassifier / StackingRegressor
        # rather than a subclass, so there is no bespoke ensemble logic to keep in
        # step with upstream sklearn. Everything it needs is passed as plain
        # kwargs; the group-aware inner CV travels in ``cv``.
        from sklearn.ensemble import StackingClassifier, StackingRegressor
        rs = fixed_model_params.pop("random_state", RANDOM_STATE)
        comps = _build_ensemble_components(
            task_type,
            rs,
            component_params=fixed_model_params.pop("component_params", None),
        )
        kw = {k: fixed_model_params.pop(k) for k in
              ("final_estimator", "cv", "stack_method", "passthrough")
              if k in fixed_model_params}
        if task_type == "classification":
            kw.setdefault("stack_method", "predict_proba")
        else:
            # StackingRegressor has no ``stack_method``: it always stacks the
            # bases' plain predictions.
            kw.pop("stack_method", None)
        kw.setdefault("passthrough", False)
        if "cv" not in kw:
            # No group labels reached us (e.g. an arm without groups_train.csv):
            # fall back to the plain stratified k-fold, matching the base models.
            kw["cv"] = create_cv(task_type, CV_SPLITS, rs)
        if "final_estimator" not in kw:
            kw["final_estimator"] = _default_meta_learner(task_type)
        cls = StackingClassifier if task_type == "classification" else StackingRegressor
        # Components are already pinned single-threaded and the OUTER searcher
        # parallelises over candidates; nesting both layers OOM-kills workers.
        return cls(estimators=comps, n_jobs=1, **kw)
    # Force the ESTIMATOR to run single-threaded. The outer searcher
    # (RandomizedSearchCV/GridSearchCV) already parallelises over candidates
    # via its own n_jobs. Setting n_jobs on BOTH layers causes nested loky
    # subprocess spawning (6 x 6 on Windows spawn), which OOM-kills workers
    # (TerminatedWorkerError). Keep parallelism at the searcher level only.
    #
    # Only rf / ert / xgb / lgb accept n_jobs; gbdt and svm do not.
    if model_type in ("rf", "ert", "xgb", "lgb", "knn"):
        fixed_model_params["n_jobs"] = 1
    if model_type == "hgb":
        from sklearn.ensemble import (HistGradientBoostingClassifier,
                                      HistGradientBoostingRegressor)
        cls = (HistGradientBoostingClassifier if task_type == "classification"
               else HistGradientBoostingRegressor)
        return cls(**fixed_model_params)
    if model_type == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        cls = MLPClassifier if task_type == "classification" else MLPRegressor
        return cls(**fixed_model_params)
    if model_type == "logreg":
        if task_type == "classification":
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(**fixed_model_params)
        from sklearn.linear_model import Ridge
        return Ridge(**fixed_model_params)
    if model_type == "knn":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if task_type == "classification" else KNeighborsRegressor
        return cls(**fixed_model_params)
    if model_type == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(**fixed_model_params)
    if model_type == "qda":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        return QuadraticDiscriminantAnalysis(**fixed_model_params)
    if model_type == "gnb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(**fixed_model_params)
    if model_type == "gp":
        from sklearn.gaussian_process import GaussianProcessClassifier
        return GaussianProcessClassifier(**fixed_model_params)
    if model_type == "ada":
        from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
        cls = AdaBoostClassifier if task_type == "classification" else AdaBoostRegressor
        return cls(**fixed_model_params)
    if model_type == "lsvc":
        from sklearn.svm import LinearSVC
        return LinearSVC(**fixed_model_params)

    if model_type == "xgb":
        from xgboost import XGBRegressor, XGBClassifier
        cls = XGBRegressor if task_type == "regression" else XGBClassifier
        return cls(**fixed_model_params)
    if model_type == "lgb":
        from lightgbm import LGBMRegressor, LGBMClassifier
        cls = LGBMRegressor if task_type == "regression" else LGBMClassifier
        return cls(**fixed_model_params)

    model_map = {
        "regression": {
            "rf": RandomForestRegressor,
            "ert": ExtraTreesRegressor,
            "svm": SVR,
            "gbdt": GradientBoostingRegressor,
        },
        "classification": {
            "rf": RandomForestClassifier,
            "ert": ExtraTreesClassifier,
            "svm": SVC,
            "gbdt": GradientBoostingClassifier,
        },
    }
    if task_type not in model_map or model_type not in model_map[task_type]:
        raise ValueError(f"Unsupported model_type '{model_type}' for task_type '{task_type}'")
    return model_map[task_type][model_type](**fixed_model_params)


VOTE_COMPONENTS = ["rf", "ert", "svm", "gbdt", "xgb", "lgb"]

# Lower bound of a searched component weight. Kept strictly positive so a
# candidate can never degenerate into an all-zero weight vector (which makes
# sklearn's weighted average raise / return NaN).
VOTE_WEIGHT_MIN = 0.05
VOTE_WEIGHT_MAX = 2.0


def _weight_attr(name: str) -> str:
    return f"w_{name}"


# ``stack`` aggregates the same six bases as ``vote`` (see
# ``_build_ensemble_components``), but replaces the weighted average with a
# meta-learner fitted on the bases' out-of-fold predictions.
STACK_META_C = (1e-3, 1e2)        # loguniform bounds for the meta-learner's C
STACK_META_ALPHA = (1e-3, 1e2)    # loguniform bounds for the meta-learner's alpha


class _IndexedGroupCV:
    """Group-disjoint folds for a SUBSET of the training rows.

    Why this exists
    ---------------
    ``StackingClassifier`` / ``StackingRegressor`` generate their meta-features
    with an internal CV. A leaked meta-feature is worse than a leaked HPO score:
    the leak lands in the stage that decides how to weight the bases, so the inner
    CV has to be group-disjoint too.

    Two obvious approaches are both wrong:

    * A precomputed list of ``(train_idx, test_idx)`` pairs is WRONG. Its indices
      refer to the FULL training set, while the outer searcher hands the estimator
      an arbitrary subset (the outer fold's training rows) -- so the indices run
      out of bounds as soon as the subset is smaller.
    * A bare ``StratifiedGroupKFold`` is WRONG because the labels never arrive:
      ``StackingClassifier.fit`` takes no ``groups``, and the searcher that calls
      it does not forward them.

    What does work: the outer searcher slices rows with ``_safe_indexing``, which
    PRESERVES a pandas ``Index``. The incoming ``X`` therefore still carries the
    original row positions in ``X.index``, so every subset row's group can be
    looked up exactly -- no row matching, no positional guessing.

    This also covers the strategies whose searcher cannot forward extra ``fit``
    kwargs (``OptunaSearchCV`` backs ``bayes`` / ``optuna`` / ``bohb`` and accepts
    none), so all six strategies get identical inner-CV semantics rather than the
    ensemble arm silently changing meaning with the search strategy.

    Like ``WeightedVotingClassifier``, a fitted artifact holding this object needs
    this module registered under its load alias before unpickling; the axis sweep
    scripts do that in ``register_vote_module``.
    """

    def __init__(self, groups, task_type: str = "classification",
                 random_state: int = RANDOM_STATE, n_splits: int = CV_SPLITS):
        import numpy as np
        self.groups = np.asarray(groups)
        self.task_type = task_type
        self.random_state = random_state
        self.n_splits = n_splits

    def _positions(self, X):
        """Recover each incoming row's position in the full training set."""
        import numpy as np
        n = len(X)
        idx = getattr(X, "index", None)
        if idx is not None:
            pos = np.asarray(idx)
            if (pos.dtype.kind == "i" and len(pos) == n
                    and pos.min() >= 0 and pos.max() < len(self.groups)):
                return pos
        if n == len(self.groups):
            return np.arange(n)
        raise ValueError(
            f"_IndexedGroupCV cannot align {n} rows with the "
            f"{len(self.groups)} known group labels: the DataFrame Index carrying "
            f"the row positions was lost (was X converted to a numpy array?). "
            f"Refusing to fall back to a group-blind split, which would leak "
            f"meta-features across rows of the same paper."
        )

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        import numpy as np
        g = self.groups[self._positions(X)]
        k = max(2, min(int(self.n_splits), len(np.unique(g))))
        if self.task_type == "classification":
            splitter = StratifiedGroupKFold(n_splits=k, shuffle=True,
                                            random_state=self.random_state)
            return splitter.split(np.zeros((len(g), 1)), y, g)
        # Regression: the target is continuous, so a stratified splitter rejects
        # it ("Supported target types are: ('binary', 'multiclass')").
        splitter = GroupKFold(n_splits=k, shuffle=True,
                              random_state=self.random_state)
        return splitter.split(np.zeros((len(g), 1)), y, g)


class _FlatWeightsMixin:
    """Expose a voting ensemble's per-component weights as FLAT SCALAR params.

    scikit-learn's ``VotingClassifier`` / ``VotingRegressor`` take ``weights`` as
    a single list, which no scipy distribution can describe - so the searchers in
    this module (which sample one scalar per distribution) cannot tune it. This
    mixin republishes the list as one ``w_<component>`` float per component, so
    ``grid`` / ``halving`` / ``random`` / ``bayes`` can all tune the aggregation
    weights with no changes to the search engine.

    ``weights`` itself becomes a read-only view assembled from those scalars, and
    the inherited setter is a no-op (the parent constructor assigns it).
    """

    @property
    def weights(self):
        return [float(getattr(self, _weight_attr(name), 1.0))
                for name, _ in self.estimators]

    @weights.setter
    def weights(self, value):
        # Parent __init__ assigns weights=None; the value is derived, so ignore.
        return


class WeightedVotingRegressor(_FlatWeightsMixin, _SkVotingRegressor):
    """``VotingRegressor`` with tunable flat ``w_<component>`` weights."""

    def __init__(self, estimators, w_rf=1.0, w_ert=1.0, w_svm=1.0, w_gbdt=1.0,
                 w_xgb=1.0, w_lgb=1.0, n_jobs=None, verbose=False):
        self.w_rf, self.w_ert, self.w_svm = w_rf, w_ert, w_svm
        self.w_gbdt, self.w_xgb, self.w_lgb = w_gbdt, w_xgb, w_lgb
        super().__init__(estimators=estimators, weights=None,
                         n_jobs=n_jobs, verbose=verbose)


class WeightedVotingClassifier(_FlatWeightsMixin, _SkVotingClassifier):
    """``VotingClassifier`` with tunable flat ``w_<component>`` weights."""

    def __init__(self, estimators, voting="soft", w_rf=1.0, w_ert=1.0, w_svm=1.0,
                 w_gbdt=1.0, w_xgb=1.0, w_lgb=1.0, n_jobs=None,
                 flatten_transform=True, verbose=False):
        self.w_rf, self.w_ert, self.w_svm = w_rf, w_ert, w_svm
        self.w_gbdt, self.w_xgb, self.w_lgb = w_gbdt, w_xgb, w_lgb
        super().__init__(estimators=estimators, voting=voting, weights=None,
                         n_jobs=n_jobs, flatten_transform=flatten_transform,
                         verbose=verbose)


def _build_ensemble_components(task_type: str, random_state: int = RANDOM_STATE,
                               component_params=None):
    """Instantiate the six MVP base estimators that an ensemble aggregates.

    Shared by ``vote`` (a weighted average of the bases' probabilities) and
    ``stack`` (a meta-learner over the bases' out-of-fold predictions). Both
    aggregate the SAME six bases with the SAME default params, so a
    vote-vs-stack comparison isolates the *aggregation rule* instead of
    confounding it with a different component pool.

    By default each component uses the SAME fixed params a ``default``-mode
    single-model run would use, so the ensemble is a pure aggregation of the six
    baseline models - no component-level HPO is performed (that is intentional;
    the ensemble is then comparable as a fixed model in ablations).

    ``component_params`` optionally maps a base-model name to a param dict that
    is merged on top of that component's defaults. Unknown names are ignored.
    Use it to assemble an ensemble of already-tuned components, e.g.
    ``{"rf": {"n_estimators": 889, "max_depth": 36}, "svm": {"C": 1000.0}}``.
    """
    base_builders = {
        "rf": rf_parameters, "ert": ert_parameters, "svm": svm_parameters,
        "gbdt": gbdt_parameters, "xgb": xgb_parameters, "lgb": lgb_parameters,
    }
    overrides = component_params or {}
    comps = []
    for name in VOTE_COMPONENTS:
        fixed, _, _ = base_builders[name](task_type, "random", random_state)
        if name in overrides:
            fixed = {**fixed, **overrides[name]}
        est = create_estimator(task_type, name, **fixed)
        comps.append((name, est))
    return comps


def vote_parameters(task_type: str, search_type: str = "random",
                    random_state: int = RANDOM_STATE, tune_weights: bool = True):
    """Parameter builder for the ``vote`` ensemble model.

    Returns ``(fixed_model_params, search_model_params, searcher_params)``.

    The ensemble's components are NOT tuned here (that is deliberate - see
    ``_build_ensemble_components``). What IS tunable is the **aggregation weight** of
    each component, published as one flat ``w_<component>`` scalar by
    ``WeightedVotingRegressor`` / ``WeightedVotingClassifier``. Equal weighting
    wastes the spread between a strong and a weak component, so searching these
    six scalars is usually the highest-value knob on the ensemble.

    * ``tune_weights=True`` (default) - search space is six
      ``uniform(VOTE_WEIGHT_MIN, VOTE_WEIGHT_MAX)`` weights. Any search strategy
      works unchanged; weights are relative (sklearn normalises internally).
    * ``tune_weights=False`` - returns an EMPTY search space, so
      ``create_searcher`` falls back to ``_IdentitySearch`` and the ensemble is
      fitted once as a fixed, equal-weight, default-only model. Use this to keep
      the ensemble comparable with the base models' ``default`` HP mode.

    For classification, ``fixed_model_params["voting"]`` selects the aggregation
    rule:
      * ``"hard"`` - majority label vote (no ``predict_proba`` needed).
      * ``"soft"`` - average of class probabilities (requires every base model to
        expose ``predict_proba``; all six MVP models do).
    Regression always averages predictions, the analogue of soft voting.
    """
    fixed = {}
    if task_type == "classification":
        # MUST be "soft": hard voting exposes no predict_proba, and the trainer
        # needs it for AUC and for the axis ranking scores. All six MVP bases
        # expose predict_proba (svm via probability=True), so soft is safe.
        fixed["voting"] = "soft"
    search = {}
    if tune_weights:
        span = VOTE_WEIGHT_MAX - VOTE_WEIGHT_MIN
        search = {_weight_attr(n): uniform(loc=VOTE_WEIGHT_MIN, scale=span)
                  for n in VOTE_COMPONENTS}
    return fixed, search, _searcher_cfg(task_type, search_type)


def stack_parameters(task_type: str, search_type: str = "random",
                     random_state: int = RANDOM_STATE, tune_meta: bool = True):
    """Parameter builder for the ``stack`` ensemble model.

    Returns ``(fixed_model_params, search_model_params, searcher_params)``.

    ``stack`` keeps a weighted average's *inputs* -- the same six bases, at their
    defaults unless ``component_params`` is supplied -- but replaces the
    aggregation rule with a **meta-learner** fitted on the bases' out-of-fold
    predictions. That makes ``vote`` vs ``stack`` a clean contrast of aggregation
    rules over an identical component pool.

    Only the meta-learner is tuned here; the bases stay fixed, mirroring
    ``vote_parameters`` so both ensembles are compared on equal terms.

    * ``tune_meta=True`` (default) - search the meta-learner's regularisation
      (``final_estimator__C`` for the logistic meta-learner,
      ``final_estimator__alpha`` for the ridge one) over a log-uniform range.
    * ``tune_meta=False`` - empty search space, so ``create_searcher`` falls back
      to ``_IdentitySearch`` and the ensemble is fitted once at the default
      regularisation.

    The internal ``cv`` that builds the meta-features is injected by
    ``create_searchers`` whenever group labels are available -- it MUST be
    group-disjoint, see ``_IndexedGroupCV``. Without labels it falls back to
    ``create_cv``, matching the base models.
    """
    fixed = {"final_estimator": _default_meta_learner(task_type),
             "passthrough": False}
    if task_type == "classification":
        # StackingRegressor has no ``stack_method`` parameter.
        fixed["stack_method"] = "predict_proba"
    search = {}
    if tune_meta:
        if task_type == "classification":
            search = {"final_estimator__C": loguniform(*STACK_META_C)}
        else:
            search = {"final_estimator__alpha": loguniform(*STACK_META_ALPHA)}
    return fixed, search, _searcher_cfg(task_type, search_type)


def create_scorer(task_type: str):
    if task_type == "classification":
        return make_scorer_safe(f1_score, average="weighted", zero_division=0, greater_is_better=True)
    elif task_type == "regression":
        return make_scorer_safe(mean_squared_error, greater_is_better=False)
    raise ValueError("task_type must be 'regression' or 'classification'")


def make_scorer_safe(*args, **kwargs):
    from sklearn.metrics import make_scorer
    return make_scorer(*args, **kwargs)


class GroupAwareCV:
    """Bind group labels into a splitter so no searcher has to forward them.

    ``StratifiedGroupKFold`` needs ``groups`` at ``split`` time, but not every
    searcher passes it through: ``GridSearchCV``/``RandomizedSearchCV`` accept a
    ``groups=`` argument to ``fit``, while ``OptunaSearchCV`` accepts none at
    all. Worse, calling ``StratifiedGroupKFold.split(X, y)`` WITHOUT groups does
    not raise — it silently yields empty test folds.

    Wrapping the splitter with its labels baked in sidesteps all of that: the
    object is self-contained, so any searcher that merely accepts a ``cv``
    instance gets correct group-disjoint folds.
    """

    def __init__(self, base, groups):
        self.base = base
        self.groups = groups

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.base.get_n_splits(X, y, self.groups)

    def split(self, X, y=None, groups=None):
        # Ignore any caller-supplied groups: ours are authoritative.
        return self.base.split(X, y, self.groups)

    def __repr__(self):
        return f"GroupAwareCV({self.base!r}, n_groups={len(set(map(str, self.groups)))})"


def create_cv(task_type: str, n_splits: int = CV_SPLITS, random_state: int = RANDOM_STATE,
              groups=None):
    """Inner-HPO CV splitter.

    ``groups`` is an optional per-training-row label array. When supplied, the
    splitter keeps every group wholly inside one fold (``StratifiedGroupKFold`` /
    ``GroupKFold``). Upstream pipelines whose *outer* holdout is split by group
    (e.g. BINDS splits by ``paper_doi``) should pass it: otherwise the inner HPO
    scores candidates on folds that straddle a group boundary, which biases
    hyperparameter **selection**. The outer holdout itself stays clean either
    way, so reported test metrics are unaffected — this only makes the tuning
    criterion as honest as the evaluation.

    ``groups=None`` reproduces the legacy behaviour exactly, so existing callers
    and their caches are untouched.

    ``n_splits`` is CLAMPED to the number of distinct groups when that is
    smaller. This is not cosmetic: ``StratifiedGroupKFold(5)`` over only 4 groups
    does not raise — it returns a 5th fold with an EMPTY test set, whose score is
    ``nan``. ``GridSearchCV``/``OptunaSearchCV`` then average ``nan`` into the
    candidate score, so ``best_score_`` becomes ``nan`` and the "best" params are
    effectively arbitrary. Clamping keeps every fold non-empty. The same rule is
    applied by ``_IndexedGroupCV`` for the stacking meta-feature CV, so both
    inner-CV paths agree.
    """
    if groups is not None:
        n_groups = len(set(map(str, groups)))
        n_splits = max(2, min(int(n_splits), n_groups))
        if task_type == "classification":
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=random_state)
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if task_type == "classification":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


# >>> Explicit-grid helpers (for grid / halving strategies) >>>

def _frozen_bounds(dist, *kw_names):
    """Read a frozen scipy distribution's two shape values.

    scipy keeps them in ``.args`` when the distribution was frozen positionally
    (``uniform(0.3, 0.7)``) but in ``.kwds`` when frozen by keyword
    (``uniform(loc=0.3, scale=0.7)``). Reading only ``.args`` silently breaks on
    the keyword form, so accept both. Shared by the grid materialiser and the
    skopt space converter.
    """
    if len(dist.args) >= 2:
        return dist.args[0], dist.args[1]
    kwds = getattr(dist, "kwds", {}) or {}
    vals = list(dist.args) + [kwds[k] for k in kw_names if k in kwds]
    if len(vals) < 2:
        raise ValueError(
            f"cannot read bounds from frozen distribution: "
            f"args={dist.args} kwds={kwds}")
    return vals[0], vals[1]


def _dist_to_grid(dist, n: int = 3):
    """Convert a scipy.stats distribution into ``n`` explicit candidate values.

    Materialises a *small* explicit grid for ``GridSearchCV`` /
    ``HalvingGridSearchCV`` from the SAME search spaces that ``random`` /
    ``bayes`` / ``optuna`` sample continuously.
    """
    # scipy frozen-dist types are generic (rv_discrete_frozen /
    # rv_continuous_frozen); we must dispatch on the distribution family name.
    try:
        dist_name = dist.dist.name
    except AttributeError:
        dist_name = type(dist).__name__

    def _bounds(*kw_names):
        return _frozen_bounds(dist, *kw_names)

    if dist_name == "randint":
        low, high = _bounds("low", "high")  # samples in [low, high)
        if n <= 1:
            # Collapsed to a single value -> use the MIDPOINT (not the lower
            # bound). Using `low` here is dangerous: e.g. for many search
            # spaces the first sampled value would be the smallest, which for
            # learning_rate-like log params is near-zero and degenerates the
            # model to a constant predictor (R2 ~ 0).
            return [int(round((low + high - 1) / 2))]
        vals = [int(round(v)) for v in np.linspace(low, high - 1, num=n)]
        out, seen = [], set()
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out or [int(low)]
    if dist_name == "uniform":
        loc, scale = _bounds("loc", "scale")  # samples in [loc, loc + scale]
        if n <= 1:
            return [float(loc + scale / 2.0)]  # midpoint
        return [float(round(v, 6)) for v in np.linspace(loc, loc + scale, num=n)]
    if dist_name == "loguniform":
        a, b = _bounds("a", "b")
        if n <= 1:
            # Geometric midpoint sqrt(a*b) - representing the *scale* of the
            # log range, NOT the tiny lower bound `a`. Critical for
            # learning_rate where a=1e-4 would otherwise pin the model to a
            # near-zero rate and produce a constant (degenerate) predictor.
            return [float(round((a * b) ** 0.5, 8))]
        return [float(round(v, 8)) for v in np.logspace(np.log10(a), np.log10(b), num=n)]
    # Fallback: single representative draw.
    return [float(dist.rvs(random_state=0))]


def _build_explicit_grid(dists: dict, max_combos: int = GRID_MAX_COMBINATIONS, start_n: int = 3) -> dict:
    """Build an explicit grid (key -> list) whose cartesian size ≤ ``max_combos``.

    Greedily shrinks the highest-cardinality dimension until the full cartesian
    product fits under the cap — guaranteeing the baseline grid stays *small*
    (few combinations), as required for the exhaustive-but-cheap baseline.
    """
    keys = list(dists.keys())
    n_per = {k: start_n for k in keys}
    points = {k: _dist_to_grid(dists[k], n_per[k]) for k in keys}

    def _prod():
        p = 1
        for v in points.values():
            p *= max(1, len(v))
        return p

    while _prod() > max_combos:
        shrinkable = [k for k in keys if len(points[k]) > 1]
        if not shrinkable:
            break
        # Shrink the LAST dimension first. The parameter dicts declare the
        # *core* hyperparameters (n_estimators, max_depth / num_leaves,
        # learning_rate, ...) first, so collapsing from the tail keeps those
        # varied and yields a meaningful grid. Collapsing from the head (the
        # old behaviour) pinned learning_rate to its lower bound and produced
        # degenerate constant predictors for xgb / lgb.
        k = shrinkable[-1]
        n_per[k] -= 1
        points[k] = _dist_to_grid(dists[k], n_per[k])
    return points


def _to_skopt_spaces(search_model_params: dict) -> dict:
    """Convert scipy.stats distributions to skopt Space objects for BayesSearchCV."""
    from skopt.space import Integer, Real
    spaces = {}
    for name, dist in search_model_params.items():
        try:
            dist_name = dist.dist.name
        except AttributeError:
            dist_name = type(dist).__name__
        if dist_name == "randint":
            low, high = _frozen_bounds(dist, "low", "high")
            spaces[name] = Integer(int(low), int(high) - 1)
        elif dist_name == "uniform":
            loc, scale = _frozen_bounds(dist, "loc", "scale")
            spaces[name] = Real(float(loc), float(loc) + float(scale), prior="uniform")
        elif dist_name == "loguniform":
            a, b = _frozen_bounds(dist, "a", "b")
            spaces[name] = Real(float(a), float(b), prior="log-uniform")
        else:
            # Fallback: pass through as-is (BayesSearchCV may accept it)
            spaces[name] = dist
    return spaces


_OPTUNA_SEARCHER_MOD = None

def _load_optuna_searcher():
    """Lazily import the Optuna sklearn-compatible wrapper from this skill dir.

    Loaded by file path (not sys.path) so it works even when model_parameters is
    imported under a collision-safe module name inside the gateway.
    """
    global _OPTUNA_SEARCHER_MOD
    if _OPTUNA_SEARCHER_MOD is None:
        import importlib.util as _ilu
        d = Path(__file__).resolve().parent
        spec = _ilu.spec_from_file_location(
            f"optuna_searcher_{d.name.replace('-', '_')}", str(d / "optuna_searcher.py"))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OPTUNA_SEARCHER_MOD = mod
    return _OPTUNA_SEARCHER_MOD


_GP_SAMPLER_MOD = None


def _load_gp_sampler():
    """Lazily import the torch-free GP sampler from this skill dir (path-based)."""
    global _GP_SAMPLER_MOD
    if _GP_SAMPLER_MOD is None:
        import importlib.util as _ilu
        d = Path(__file__).resolve().parent
        spec = _ilu.spec_from_file_location(
            f"gp_sampler_{d.name.replace('-', '_')}", str(d / "gp_sampler.py"))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GP_SAMPLER_MOD = mod
    return _GP_SAMPLER_MOD


# <<< Explicit-grid helpers <<<


class _IdentitySearch:
    """Passthrough searcher for models with NO tunable hyperparameters (e.g. the
    ``vote`` ensemble, whose components use skill defaults).

    Exposes the same surface the trainer expects from a scikit-learn
    ``*SearchCV`` object (``best_estimator_``, ``best_params_``, ``best_score_``,
    ``fit``, ``predict``, ``predict_proba``) so the caller loop is unchanged: it
    simply fits the estimator once and reads ``best_estimator_``.
    """

    def __init__(self, estimator, searcher_cfg: dict = None):
        self.estimator = estimator
        self.best_estimator_ = estimator
        self.best_params_ = {}
        self.best_score_ = None
        self.searcher_cfg = dict(searcher_cfg or {})

    def fit(self, X, y=None, groups=None, **fit_kw):
        # ``groups`` is accepted and ignored: this passthrough runs no CV, but the
        # trainer forwards groups whenever a task ships group labels.
        self.estimator.fit(X, y, **fit_kw)
        return self

    def predict(self, X):
        return self.estimator.predict(X)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


def create_searcher(search_type: str, estimator, search_model_params: dict = None, searcher_params: dict = None):
    """Build the hyperparameter searcher for the chosen strategy.

    Strategies:
      * ``random``  — ``RandomizedSearchCV`` (samples n_iter from scipy dists).
      * ``grid``    — ``GridSearchCV`` over a small explicit grid (BASELINE).
      * ``halving`` — ``HalvingGridSearchCV`` (successive halving, lighter dep).
      * ``bayes``   — ``OptunaSearchCV`` + torch-free GP sampler (Gaussian-process Bayes; sklearn GP).
      * ``optuna``  — ``OptunaSearchCV`` (TPE sampler; optuna).

    ``random`` / ``bayes`` / ``optuna`` consume the scipy distributions directly;
    ``grid`` / ``halving`` convert them to explicit grids via ``_build_explicit_grid``.
    """
    search_model_params = search_model_params or {}
    searcher_params = dict(searcher_params or {})
    if not search_model_params:
        # No tunable hyperparameters (e.g. the ``vote`` ensemble whose components
        # use skill defaults). Wrap the estimator in a passthrough so the trainer
        # can treat it uniformly with the HPO strategies.
        return _IdentitySearch(estimator, searcher_params)
    if search_type == "random":
        from sklearn.model_selection import RandomizedSearchCV
        return RandomizedSearchCV(estimator=estimator, param_distributions=search_model_params, **searcher_params)
    if search_type == "grid":
        from sklearn.model_selection import GridSearchCV
        grid = _build_explicit_grid(search_model_params, GRID_MAX_COMBINATIONS)
        searcher_params.pop("random_state", None)  # GridSearchCV is deterministic
        return GridSearchCV(estimator=estimator, param_grid=grid, **searcher_params)
    if search_type == "halving":
        from sklearn.experimental import enable_halving_search_cv  # noqa
        from sklearn.model_selection import HalvingGridSearchCV
        grid = _build_explicit_grid(search_model_params, HALVING_MAX_CANDIDATES)
        return HalvingGridSearchCV(estimator=estimator, param_grid=grid, **searcher_params)
    if search_type == "bayes":
        # Genuine Gaussian-Process Bayesian optimizer, torch-free.
        #   * skopt 0.10.2 (final/unmaintained) segfaults at fit() under the
        #     current scikit-learn on real multi-column / OneHot pipelines.
        #   * optuna's built-in GPSampler needs `torch` (not installed, heavy).
        # We back the "bayes" strategy with OptunaSearchCV + a custom GP sampler
        # (sklearn GaussianProcessRegressor + Expected Improvement). It stays a
        # real Bayesian optimizer and remains distinct from "optuna" (TPE).
        mod = _load_optuna_searcher()
        gp_mod = _load_gp_sampler()
        gp = gp_mod.GPSamplerTorchFree(seed=searcher_params.get("random_state", RANDOM_STATE))
        return mod.OptunaSearchCV(estimator=estimator,
                                  search_distributions=search_model_params,
                                  sampler=gp, **searcher_params)
    if search_type == "optuna":
        mod = _load_optuna_searcher()
        return mod.OptunaSearchCV(estimator=estimator, search_distributions=search_model_params, **searcher_params)
    if search_type == "bohb":
        # BOHB = TPE sampler + HyperbandPruner (staged incremental-data eval).
        # The pruner is created inside fit() lazily so optuna isn't imported
        # at module level.
        mod = _load_optuna_searcher()
        return mod.OptunaSearchCV(estimator=estimator, search_distributions=search_model_params,
                                  pruner="hyperband", **searcher_params)
    raise ValueError(f"search_type must be one of {SEARCH_STRATEGIES}")


def create_searchers(model_names: list[str], task_type: str, search_type: str = "random",
                     n_jobs: int | None = None, random_state: int = RANDOM_STATE,
                     component_params: dict | None = None, groups=None):
    """Build (name, searcher) pairs for the requested models.

    The six MVP models plus two ensembles over them are supported: ``vote`` (a
    weighted average of the bases' probabilities) and ``stack`` (a meta-learner
    over the bases' out-of-fold predictions). ``search_type`` selects the HPO
    strategy (one of ``SEARCH_STRATEGIES``): ``grid`` is the exhaustive cheap
    baseline, while ``halving`` / ``bayes`` / ``optuna`` are heuristic
    comparisons. The trainer passes ``search_type`` straight through.

    ``vote`` tunes **only its six component weights**: ``vote_parameters``
    defaults to ``tune_weights=True``, so ``w_rf`` … ``w_lgb`` are searched and
    the result is NOT a fixed default-only model. (An earlier revision of this
    docstring claimed the opposite; the code has always searched the weights.)
    ``stack`` tunes only its meta-learner's regularisation. In both cases the six
    base *estimators* stay at their own defaults unless the caller supplies
    ``component_params`` — a ``{model_name: params}`` mapping forwarded to
    ``create_estimator`` — which is how you build an ensemble over already-tuned
    bases. Without it, an ensemble vs ``xgb`` comparison pits an untuned ensemble
    against a tuned base and cannot isolate the ensemble's contribution.

    ``groups`` (optional, one label per training row) makes the inner HPO CV
    group-aware; see ``create_cv``. For ``stack`` it additionally makes the
    internal meta-feature CV group-disjoint, which is essential — see
    ``_IndexedGroupCV``.
    """
    searchers = []
    param_builders = {
        "rf": lambda tt, st: rf_parameters(tt, st, random_state),
        "ert": lambda tt, st: ert_parameters(tt, st, random_state),
        "svm": lambda tt, st: svm_parameters(tt, st, random_state),
        "gbdt": lambda tt, st: gbdt_parameters(tt, st, random_state),
        "xgb": lambda tt, st: xgb_parameters(tt, st, random_state),
        "lgb": lambda tt, st: lgb_parameters(tt, st, random_state),
        "vote": lambda tt, st: vote_parameters(tt, st, random_state),
        "stack": lambda tt, st: stack_parameters(tt, st, random_state),
    }
    for name in model_names:
        if name not in param_builders:
            raise ValueError(
                f"Unknown or unsupported model '{name}'. "
                f"Supported (MVP): {sorted(param_builders)}"
            )
        fixed, search, searcher_cfg = param_builders[name](task_type, search_type)
        if component_params and name in ("vote", "stack"):
            fixed = {**fixed, "component_params": component_params}
        if groups is not None:
            if name == "stack":
                # ``StackingClassifier.fit`` accepts no ``groups``, so its internal
                # meta-feature CV cannot be made group-aware by a splitter wrapper.
                # ``_IndexedGroupCV`` recovers each subset row's group from the
                # pandas Index the searcher preserves.
                fixed = {**fixed,
                         "cv": _IndexedGroupCV(
                             groups, task_type, random_state,
                             getattr(searcher_cfg.get("cv"), "n_splits", CV_SPLITS))}
            searcher_cfg = {**searcher_cfg,
                            "cv": GroupAwareCV(
                                create_cv(task_type,
                                          getattr(searcher_cfg.get("cv"), "n_splits",
                                                  CV_SPLITS),
                                          random_state, groups=groups),
                                groups)}
        # ``vote`` / ``stack`` used to be pinned to n_jobs=1 here because their
        # estimators hold classes defined in THIS module, which a loky worker
        # could not import. That is fixed at the source now: ``core.py`` puts this
        # directory on sys.path (inherited by workers) and the sibling shim
        # ``model_parameters_traditional_ml_trainer.py`` answers the alias import.
        # So the ensembles search at the same parallelism as the base models --
        # which also removes a methodological wart, since the ensembles were
        # previously the only models searched with candidate-level parallelism
        # switched off.
        if n_jobs is not None:
            searcher_cfg = {**searcher_cfg, "n_jobs": n_jobs}
        estimator = create_estimator(task_type, name, **fixed)
        searcher = create_searcher(search_type, estimator, search, searcher_cfg)
        searchers.append((name, searcher))
    return searchers
