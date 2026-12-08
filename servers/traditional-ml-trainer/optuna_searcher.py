"""Optuna-backed hyperparameter search as an sklearn-compatible meta-estimator.

``OptunaSearchCV`` mirrors the surface of ``RandomizedSearchCV`` /
``GridSearchCV`` so it can be dropped into ``traditional-ml-trainer`` as a
*heuristic* comparison strategy alongside the grid baseline:

    * estimator            — the (fixed-param) base estimator
    * search_distributions — dict of scipy.stats distributions (randint /
                             uniform / loguniform), the SAME space as the other
                             strategies
    * fit(X, y)            — runs an Optuna TPE study (n_trials == n_iter) using
                             cross_val_score with the trainer's scorer + cv
    * best_estimator_      — refit on the full training set with the best params
    * best_params_ / best_score_ / predict / predict_proba / score

It subclasses ``sklearn.base.BaseEstimator`` + ``MetaEstimatorMixin`` so it is
``clone``-compatible (the trainer clones the searcher before fitting, and the
gateway loads ``model_parameters`` under a collision-safe module name).

Dependency: ``optuna`` — imported lazily inside ``fit`` so this module is
importable without optuna installed (the wrapper is only *built* when the
trainer requests ``search_strategy="optuna"``).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone as _sk_clone
from sklearn.model_selection import cross_val_score


def _dist_bounds(dist, *kw_names):
    """Read a frozen scipy distribution's two shape values.

    scipy keeps them in ``.args`` when the distribution was frozen positionally
    (``uniform(0.3, 0.7)``) but in ``.kwds`` when frozen by keyword
    (``uniform(loc=0.3, scale=0.7)``). Reading only ``.args`` silently breaks on
    the keyword form, so accept both.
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


# scipy.stats distribution type -> Optuna suggestion
def _suggest(trial, name, dist):
    # scipy frozen-dist types are generic (rv_discrete_frozen /
    # rv_continuous_frozen); dispatch on the distribution family name.
    try:
        dist_name = dist.dist.name
    except AttributeError:
        dist_name = type(dist).__name__
    if dist_name == "randint":
        low, high = _dist_bounds(dist, "low", "high")  # scipy randint: [low, high)
        return int(trial.suggest_int(name, int(low), int(high) - 1))
    if dist_name == "uniform":
        loc, scale = _dist_bounds(dist, "loc", "scale")  # [loc, loc + scale]
        return float(trial.suggest_float(name, float(loc), float(loc + scale)))
    if dist_name == "loguniform":
        a, b = _dist_bounds(dist, "a", "b")  # uniform in log space
        return float(trial.suggest_float(name, float(a), float(b), log=True))
    # Fallback: single representative draw.
    return float(dist.rvs(random_state=0))


class OptunaSearchCV(BaseEstimator, MetaEstimatorMixin):
    """Heuristic hyperparameter search via Optuna TPE.

    Parameters
    ----------
    estimator : sklearn estimator
        Base estimator (fixed params only; search params are layered per trial).
    search_distributions : dict[str, scipy.stats distribution]
        Parameter search space expressed as scipy.stats distributions.
    cv : int or cv splitter
        Cross-validation splitter (from ``model_parameters.create_cv``).
    scoring : sklearn scorer
        Scorer used to evaluate each trial (``greater_is_better`` drives the
        study direction).
    refit : bool, default True
        Refit ``best_estimator_`` on the full data after the study.
    n_jobs : int, default 1
        Parallelism for the per-trial ``cross_val_score``. Single-level only —
        each trial's estimator is itself single-threaded, so this never nests
        with the estimator's own parallelism (avoids the loky OOM issue).
    n_iter : int, default 60
        Number of Optuna trials (== RandomizedSearchCV ``n_iter``).
    random_state : int, optional
        Seed for the TPE sampler.
    pruner : optuna.pruners.BasePruner or str, optional
        If ``"hyperband"`` (str), an ``optuna.pruners.HyperbandPruner`` is
        created inside ``fit()``.  If a pruner instance is given it is used
        as-is.  When set, the trial objective performs **staged** evaluation
        (incremental data fractions [0.1, 0.25, 0.5, 1.0]) and calls
        ``trial.report`` so the pruner can prune unpromising trials early.
        Used by ``search_strategy="bohb"`` for BOHB-style optimization.
    verbose : int, default 0
        Placeholder for sklearn API parity (unused).
    """

    def __init__(self, estimator=None, search_distributions=None, cv=None,
                 scoring=None, refit=True, n_jobs=1, n_iter=60,
                 random_state=None, pruner=None, sampler=None, verbose=0):
        self.estimator = estimator
        self.search_distributions = search_distributions
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.n_jobs = n_jobs
        self.n_iter = n_iter
        self.random_state = random_state
        self.pruner = pruner
        # sampler: optional optuna sampler instance. When None, a TPESampler is
        # created in fit(). Injecting a GPSampler lets the "bayes" strategy reuse
        # this CV harness as a Gaussian-Process Bayesian optimizer (skopt's
        # BayesSearchCV segfaults under the current scikit-learn).
        self.sampler = sampler
        self.verbose = verbose

    # ── fit ──
    def fit(self, X, y):
        import optuna
        from optuna.samplers import TPESampler

        if self.estimator is None:
            raise ValueError("OptunaSearchCV requires an `estimator`.")
        if not self.search_distributions:
            raise ValueError("OptunaSearchCV requires `search_distributions`.")

        greater_is_better = getattr(self.scoring, "greater_is_better", True)
        direction = "maximize" if greater_is_better else "minimize"

        base_estimator = self.estimator
        scoring = self.scoring
        cv = self.cv
        n_jobs = int(self.n_jobs) if self.n_jobs else 1

        # Keep X as-is (DataFrame preferred). The pipeline's ColumnTransformer
        # resolves features by column *name*; once X becomes a raw ndarray,
        # sklearn CV hands numpy arrays to fit() and the named-column transformer
        # fails with "'numpy.ndarray' object has no attribute 'columns'". Passing
        # the original container lets sklearn's CV preserve column names per fold.
        _X = X
        _y = np.asarray(y)
        n_total = len(_X)
        pruner = self.pruner
        if isinstance(pruner, str) and pruner == "hyperband":
            from optuna.pruners import HyperbandPruner
            pruner = HyperbandPruner(min_resource=1, max_resource=4, reduction_factor=3)

        if pruner is None:
            # ── flat (no pruning) ──
            def objective(trial):
                params = {name: _suggest(trial, name, dist)
                          for name, dist in self.search_distributions.items()}
                est = _sk_clone(base_estimator)
                est.set_params(**params)
                scores = cross_val_score(est, _X, _y, cv=cv, scoring=scoring, n_jobs=n_jobs)
                return float(np.mean(scores))
        else:
            # ── BOHB: staged evaluation with incremental data fractions ──
            _FRACTIONS = [0.1, 0.25, 0.5, 1.0]

            def objective(trial):
                params = {name: _suggest(trial, name, dist)
                          for name, dist in self.search_distributions.items()}
                est = _sk_clone(base_estimator)
                est.set_params(**params)
                best_score = None
                for step, frac in enumerate(_FRACTIONS):
                    n = max(int(n_total * frac), max(2, cv if isinstance(cv, int) else 2))
                    subset = np.random.RandomState(step * 1000 + trial.number).choice(
                        n_total, size=n, replace=False)
                    scores = cross_val_score(est, _X.iloc[subset], _y[subset],
                                             cv=cv, scoring=scoring, n_jobs=n_jobs)
                    score = float(np.mean(scores))
                    best_score = score
                    trial.report(score, step=step + 1)  # steps 1..4 aligned with min_resource=1
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                return best_score

        sampler = self.sampler if self.sampler is not None else TPESampler(seed=self.random_state)
        study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
        # Trials run sequentially (n_jobs=1); parallelism lives inside each
        # trial's cross_val_score. This keeps a single loky level.
        study.optimize(objective, n_trials=int(self.n_iter),
                       n_jobs=1, show_progress_bar=False)

        self.best_params_ = dict(study.best_params)
        best_est = _sk_clone(base_estimator)
        best_est.set_params(**self.best_params_)
        if self.refit:
            best_est.fit(_X, _y)
        self.best_estimator_ = best_est
        self.best_score_ = float(study.best_value)
        self.best_index_ = 0
        self.study_ = study
        self.cv_results_ = None
        return self

    # ── prediction / scoring (delegate to best_estimator_) ──
    def predict(self, X):
        return self.best_estimator_.predict(X)

    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X)

    def decision_function(self, X):
        return self.best_estimator_.decision_function(X)

    def score(self, X, y):
        return self.best_estimator_.score(X, y)
