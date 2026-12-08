# Vote ensemble (traditional-ml-trainer)

A `VotingClassifier` (classification) / `VotingRegressor` (regression) over the
six MVP base models (`rf`, `ert`, `svm`, `gbdt`, `xgb`, `lgb`). It is the
integration model requested for the ablation: a single row that aggregates the six
baselines instead of competing with them.

## vote

### Task

Aggregate the six base models into one ensemble and return it as a fitted-ready
estimator.

- **Classification** - `VotingClassifier`. `voting="hard"` takes the majority
  label across the six models (no probabilities needed); `voting="soft"` averages
  each model's class probabilities (`predict_proba`) then argmax. Every base model
  exposes `predict_proba`, so both modes are valid.
- **Regression** - `VotingRegressor`. Averages the six models' continuous
  predictions. This is the regression analogue of soft voting (it averages
  outputs); there is no "hard" equivalent for continuous targets.

By default the six component estimators are built with each base model's
**skill-default fixed params** (the same config a `default`-mode single-model run
uses), so the ensemble is a pure aggregation of the six baselines. The ensemble
itself performs **no HPO**: it has no tunable hyperparameters, so `create_searcher`
returns an `_IdentitySearch` passthrough and it is fitted directly (equivalent to
the `default` HP mode for the other models).

Pass `component_params` to swap in **already-tuned** component hyperparameters
(e.g. the winning params of a previous grid/bayes sweep). Only the listed keys are
overridden; unlisted components keep their defaults and unknown names are ignored.

### Input

`create_estimator(task_type, "vote", **fixed)` where `fixed` may carry:

| Param | Type | Required | Default | Meaning |
|-------|------|----------|---------|---------|
| `voting` | str | no (classification only) | `"hard"` | `"hard"` (majority label) \| `"soft"` (averaged probabilities) |
| `random_state` | int | no | `RANDOM_STATE` | seed for the six component estimators |
| `component_params` | dict | no | `None` | `{<base_model_name>: <param_dict>}` merged on top of that component's default fixed params |

For regression `voting` is ignored (always averaging).

### Output

- Classification: `VotingClassifier(estimators=[(name, est), ...], voting=...)`.
- Regression: `VotingRegressor(estimators=[(name, est), ...])`.

Each component `est` is a fitted-ready base estimator (with `n_jobs=1` forced for
rf/ert/xgb/lgb, and `probability=True` for `svm` in classification). Wrap the
returned ensemble in a `Pipeline` with the preprocessing `ColumnTransformer`
before `.fit` on a raw table.

### Examples

Hard-voting classifier (majority label):
```
est = create_estimator("classification", "vote", voting="hard", random_state=1412)
pipe = Pipeline([("pre", pre), ("clf", est)])
pipe.fit(X_tr, y_tr)
```

Soft-voting classifier (averaged probabilities):
```
est = create_estimator("classification", "vote", voting="soft", random_state=1412)
```

Regression averaging ensemble:
```
est = create_estimator("regression", "vote", random_state=1412)
```

Ensemble over already-tuned components (params from a previous sweep):
```
tuned = {"rf": {"n_estimators": 889, "max_depth": 36},
         "svm": {"C": 1000.0, "gamma": 0.0316}}
est = create_estimator("regression", "vote", random_state=1412,
                       component_params=tuned)
```

Running it through the HPO engine (no search - passthrough):
```
fixed, search, cfg = vote_parameters("classification", "random", 1412)
# search == {}  ->  create_searcher returns _IdentitySearch(estimator)
searcher = create_searcher("bayes", est, search, cfg)
searcher.fit(X_tr, y_tr)
y_pred = searcher.best_estimator_.predict(X_te)
```

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `Input y contains NaN` during `VotingClassifier.fit` | target has missing values (e.g. hill coefficient) | drop NaN rows in y (and align X) before fit, as the training protocol does |
| `predict_proba` missing on a component | a base model cannot output probabilities | use `voting="hard"`; all six MVP models support `predict_proba`, so this only arises with a custom component |
| `all estimators must be fitted` | component built but not wrapped in a Pipeline before fit | always put the vote estimator as the final `clf` step of a `Pipeline` |
| `TypeError: __init__() got an unexpected keyword argument` | `component_params` carries a key the target estimator does not accept (e.g. a searcher-prefixed name, or a classifier-only arg on a regressor) | strip any `clf__` prefix and pass only params valid for that base model and task type |
