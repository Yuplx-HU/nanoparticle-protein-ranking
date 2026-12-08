# HPO engine API (traditional-ml-trainer)

The model factory and hyperparameter-search wrappers. All are imported from
`servers/traditional-ml-trainer/model_parameters` (exposed through
`core.create_estimator`, `core.create_searcher`, `core.create_searchers`).

Module-level constants:

| Constant | Value | Meaning |
|----------|-------|---------|
| `SUPPORTED_MODELS` | `["rf","ert","svm","gbdt","xgb","lgb","vote"]` | models `create_estimator` / `create_searchers` accept |
| `SEARCH_STRATEGIES` | `("random","grid","halving","bayes","optuna","bohb")` | strategies `create_searcher` accepts |
| `RANDOM_STATE` | `1412` | default reproducibility seed |
| `CV_SPLITS` | `5` | default CV folds inside searcher config |
| `N_ITER_DEFAULT` | `60` | default candidate count for sampling strategies |
| `GRID_MAX_COMBINATIONS` | `32` | cap on explicit grid size (baseline) |
| `HALVING_MAX_CANDIDATES` | `128` | cap on halving first-round candidates |

## create_estimator

### Task

Build a fitted-ready estimator (fixed parameters only - no search) for one model.
`xgb` / `lgb` are imported lazily so the module stays importable without those
optional dependencies. For `model_type="vote"` it returns a `VotingClassifier`
(classification) or `VotingRegressor` (regression) over the six base models.

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `task_type` | str | yes | - | `"regression"` \| `"classification"` |
| `model_type` | str | yes | - | one of `SUPPORTED_MODELS` |
| `**fixed_model_params` | kwargs | no | `{}` | constructor kwargs; for `vote` classification use `voting="hard"` (default) or `voting="soft"`, and `random_state` to seed the components |

**Side effect.** For `rf` / `ert` / `xgb` / `lgb` the `n_jobs` kwarg is forced to
`1` (parallelism stays at the searcher level). For `svm` classification,
`probability=True` is set so soft voting / probability outputs are available.

### Output

A scikit-learn compatible estimator (subclass of `BaseEstimator`) ready for
`.fit(X, y)`. For `vote` it is a `VotingClassifier` / `VotingRegressor` whose
six `estimators` are the base models built with the skill's default fixed params.

### Examples

Single base model (regression):
```
est = create_estimator("regression", "xgb", random_state=1412)
```

Vote ensemble, soft voting (classification):
```
est = create_estimator("classification", "vote", voting="soft", random_state=1412)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `Unsupported model_type '<x>' for task_type '<y>'` | model not in the per-task map (e.g. `vote` is valid for both; a typo is not) | pass a name from `SUPPORTED_MODELS` |
| `xgboost / lightgbm not installed` | optional dep missing | `pip install xgboost lightgbm` into the runtime |

## create_searcher

### Task

Wrap an estimator in a hyperparameter searcher for one strategy. Returns a
`*SearchCV` object (or a passthrough for models with no tunable hyperparameters).

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `search_type` | str | yes | - | one of `SEARCH_STRATEGIES` |
| `estimator` | estimator | yes | - | built by `create_estimator` |
| `search_model_params` | dict | no | `{}` | scipy.stats distributions (keyed by estimator param name, prefixed `clf__` when inside a Pipeline) |
| `searcher_params` | dict | no | `{}` | `cv`, `scoring`, `refit`, `n_jobs`, `random_state`, `n_iter` (sampling strategies) |

**Empty-search passthrough.** When `search_model_params` is empty (e.g. `vote`,
whose components use skill defaults), `create_searcher` returns an `_IdentitySearch`
wrapper exposing `best_estimator_`, `best_params_`, `best_score_`, `fit`,
`predict`, `predict_proba` - so callers treat it identically to a real searcher.

### Output

A search object. Call `.fit(X, y)`, then read `.best_estimator_` / `.best_params_`
/ `.best_score_`.

### Examples

```
searcher = create_searcher("bayes", est,
                           search_model_params={"clf__n_estimators": randint(100, 600)},
                           searcher_params={"cv": 5, "scoring": "r2",
                                            "refit": True, "random_state": 1412})
searcher.fit(X_tr, y_tr)
print(searcher.best_params_, searcher.best_score_)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `search_type must be one of (...)` | unknown strategy | use `SEARCH_STRATEGIES` |
| `best_estimator_ attribute missing` | returned `_IdentitySearch` but code expected a raw estimator | read `.best_estimator_` (same as a real searcher) |

## create_searchers

### Task

Build `(name, searcher)` pairs for several models in one call - the convenient
entry point for training loops.

### Input

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `model_names` | list[str] | yes | - | subset of `SUPPORTED_MODELS` |
| `task_type` | str | yes | - | `"regression"` \| `"classification"` |
| `search_type` | str | no | `"random"` | one of `SEARCH_STRATEGIES` |
| `n_jobs` | int \| None | no | `None` | override searcher `n_jobs` |
| `random_state` | int | no | `RANDOM_STATE` | seed for every model |

### Output

A list of `(model_name, searcher)` tuples, each searcher ready for `.fit`.

### Examples

```
searchers = create_searchers(["rf", "xgb", "vote"], "regression", search_type="bayes")
for name, searcher in searchers:
    searcher.fit(X_tr, y_tr)
    ...
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `Unknown or unsupported model '<x>'` | name not in the per-model builder map | use one of `rf, ert, svm, gbdt, xgb, lgb, vote` |
