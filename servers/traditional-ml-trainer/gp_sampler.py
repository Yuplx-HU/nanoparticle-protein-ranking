"""Torch-free Gaussian-Process Bayesian sampler for Optuna.

This implements a genuine Bayesian optimizer (Gaussian-process surrogate +
Expected-Improvement acquisition) that plugs into
``optuna_searcher.OptunaSearchCV`` as the ``sampler`` for the ``bayes`` search
strategy.

Why this exists
---------------
* ``skopt.BayesSearchCV`` segfaults at ``fit()`` under the current
  scikit-learn on real multi-column / OneHot pipelines (its 0.10.2 release is
  the final, unmaintained one).
* optuna's built-in ``GPSampler`` is the maintained GP equivalent but requires
  ``torch``, which is not installed in this environment and is a heavy
  dependency to pull in.

This sampler keeps the ``bayes`` strategy a real Gaussian-Process Bayesian
optimizer while remaining torch-free (it uses ``sklearn.gaussian_process``),
and stays distinct from the ``optuna`` strategy (which uses the TPE sampler).

It is a thin ``optuna.samplers.BaseSampler`` subclass:
  * ``infer_relative_search_space`` -> returns the full study space so every
    hyperparameter is tuned by the GP (not left to independent random draws).
  * ``sample_relative`` -> fits a GP on completed trials, then returns the
    parameter vector maximizing Expected Improvement.
  * ``sample_independent`` -> random draw fallback (rarely used).
"""

from __future__ import annotations

import numpy as np
import optuna
from optuna.samplers import BaseSampler
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import TrialState


def _encode(dist):
    """Map an optuna distribution to a normalized [0,1] coordinate descriptor.

    Returns (kind, low, high, log, choices, step):
      kind   : "float" | "int" | "cat"
      low    : numeric low bound (0 for categorical)
      high   : numeric high bound (1 for categorical)
      log    : whether the axis is log-scaled
      choices: list of choices for categorical, else None
      step   : integer step for int distributions, else None
    """
    if isinstance(dist, FloatDistribution):
        return ("float", float(dist.low), float(dist.high), bool(dist.log), None, None)
    if isinstance(dist, IntDistribution):
        return ("int", float(dist.low), float(dist.high), bool(dist.log), None, int(dist.step or 1))
    if isinstance(dist, CategoricalDistribution):
        choices = list(dist.choices)
        return ("cat", 0.0, 1.0, False, choices, None)
    raise ValueError(f"Unsupported distribution type: {type(dist).__name__}")


def _to_unit(value, info):
    kind, low, high, log, choices, _ = info
    if kind == "cat":
        n = len(choices)
        if n <= 1:
            return 0.0
        return choices.index(value) / (n - 1)
    v = float(value)
    if log:
        return (np.log(v) - np.log(low)) / (np.log(high) - np.log(low))
    return (v - low) / (high - low)


def _from_unit(u, info):
    kind, low, high, log, choices, step = info
    u = float(np.clip(u, 0.0, 1.0))
    if kind == "cat":
        n = len(choices)
        idx = int(round(u * (n - 1))) if n > 1 else 0
        return choices[idx]
    if log:
        v = np.exp(np.log(low) + u * (np.log(high) - np.log(low)))
    else:
        v = low + u * (high - low)
    if kind == "int":
        v = int(round((v - low) / step)) * step + int(low)
        v = max(int(low), min(int(high), v))
    return v


class GPSamplerTorchFree(BaseSampler):
    """Gaussian-Process Bayesian sampler (torch-free).

    Parameters
    ----------
    seed : int, optional
        Seed for the internal RNG used to draw candidates / cold-start samples.
    n_warmup : int, optional
        Number of purely random trials before the GP takes over. Defaults to
        ``max(5, 2 * dim)`` so the GP always has enough points to fit.
    n_candidates : int, default 256
        Number of candidate vectors sampled each acquisition step to maximize EI.
    """

    def __init__(self, seed=None, n_warmup=None, n_candidates=256):
        super().__init__()
        self._seed = seed
        self._rng = np.random.RandomState(seed if seed is not None else 0)
        self._n_warmup = n_warmup
        self._n_candidates = int(n_candidates)

    # ── optuna interface ──
    def infer_relative_search_space(self, study, trial):
        # Return the full study space so every hyperparameter is tuned by the GP.
        # The very first trial has no completed siblings yet, so the space is
        # empty and optuna falls back to sample_independent (random) for it.
        try:
            from optuna.search_space import intersection_search_space
            space = intersection_search_space(
                study.get_trials(states=(TrialState.COMPLETE,)))
            if space:
                return dict(space)
        except Exception:
            pass
        # Fallback: distributions of the first completed trial.
        for t in study.trials:
            if t.state == TrialState.COMPLETE and getattr(t, "distributions", None):
                return dict(t.distributions)
        return {}

    def sample_relative(self, study, trial, search_space):
        infos = [(name, _encode(dist)) for name, dist in search_space.items()]
        dim = len(infos)
        if dim == 0:
            return {}

        # Collect completed trials with a valid objective value.
        X_obs, y_obs = [], []
        for t in study.trials:
            if t.state != TrialState.COMPLETE or t.value is None:
                continue
            try:
                vec = [_to_unit(t.params[name], info) for name, info in infos]
            except (KeyError, ValueError):
                continue
            X_obs.append(vec)
            y_obs.append(float(t.value))
        X_obs = np.asarray(X_obs, dtype=float) if X_obs else np.empty((0, dim))
        y_obs = np.asarray(y_obs, dtype=float)

        n_warmup = self._n_warmup if self._n_warmup is not None else max(5, 2 * dim)
        if len(X_obs) < n_warmup:
            return {name: _from_unit(self._rng.uniform(0.0, 1.0), info)
                    for name, info in infos}

        # Fit GP surrogate.
        from scipy.stats import norm
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import (
            ConstantKernel,
            RBF,
            WhiteKernel,
        )
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-8, 1e1))
        )
        try:
            gp = GaussianProcessRegressor(
                kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=2
            )
            gp.fit(X_obs, y_obs)
        except Exception:
            # GP fit failed (degenerate data) -> fall back to random.
            return {name: _from_unit(self._rng.uniform(0.0, 1.0), info)
                    for name, info in infos}

        # Expected-Improvement acquisition.
        cand = self._rng.uniform(0.0, 1.0, size=(self._n_candidates, dim))
        mu, sigma = gp.predict(cand, return_std=True)
        sigma = np.maximum(sigma, 1e-9)

        maximize = study.direction == optuna.study.StudyDirection.MAXIMIZE
        f_best = float(np.max(y_obs)) if maximize else float(np.min(y_obs))
        z = (mu - f_best) / sigma if maximize else (f_best - mu) / sigma
        ei = (mu - f_best) * norm.cdf(z) + sigma * norm.pdf(z) if maximize \
            else (f_best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
        ei = np.where(np.isfinite(ei), ei, 0.0)

        x_best = cand[int(np.argmax(ei))]
        return {name: _from_unit(x_best[i], infos[i][1]) for i, (name, _) in enumerate(infos)}

    def sample_independent(self, study, trial, param_name, param_distribution):
        info = _encode(param_distribution)
        return _from_unit(self._rng.uniform(0.0, 1.0), info)
