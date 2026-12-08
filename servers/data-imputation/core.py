"""data-imputation skill — core business logic.

Second-stage producer of the ``ml_features`` contract. Takes a wide feature
table (samples x features + targets) that may contain missing values
(``data_status='feature_engineered'``) and returns a complete table
(``data_status='imputed+feature_engineered'``) ready for ml-task-builder.

Four independent entry points, one per method:
  * impute_median — per-column median (numeric) / mode (categorical)
  * impute_knn    — sklearn KNNImputer on the numeric block; categorical -> mode
  * impute_model  — sklearn IterativeImputer on the numeric block; categorical -> mode
  * impute_mice   — miceforest MICE (LightGBM chained equations) on the numeric
    block; categorical -> mode; produces `num_datasets` complete datasets.

IMPORTANT: model-based imputation (impute_model) uses sklearn's *internal*
IterativeImputer with a sklearn base estimator. MICE (impute_mice) uses the
*miceforest* package (LightGBM predictors). Neither invokes the
traditional-ml-trainer skill — doing so would create a cyclic dependency
(imputation precedes training in the pipeline). See SKILL.md / references.

sklearn is lazy-loaded so ``build()`` stays import-free of heavy deps.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


_IDENTIFIER_COLS = ("uniprot_id", "SMILES", "uid", "smiles", "uniprot")


def _make_iterative_estimator(name: str, random_state: int):
    """Map a user-facing estimator alias to a sklearn regressor.

    Accepts: ert / et -> ExtraTreesRegressor; rf / random_forest ->
    RandomForestRegressor; bayesian / bayes -> BayesianRidge; linear / ols ->
    LinearRegression.
    """
    name = (name or "ert").lower()
    _alias = {
        "ert": "extra_trees", "et": "extra_trees",
        "rf": "random_forest", "random_forest": "random_forest",
        "bayesian": "bayesian_ridge", "bayes": "bayesian_ridge",
        "linear": "linear", "ols": "linear",
    }
    name = _alias.get(name, name)
    if name == "bayesian_ridge":
        from sklearn.linear_model import BayesianRidge
        return BayesianRidge()
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=50, random_state=random_state, n_jobs=-1)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=50, random_state=random_state, n_jobs=-1)
    if name == "linear":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    raise ValueError(
        f"unknown estimator={name!r}; "
        "use 'ert' | 'rf' | 'bayesian' | 'linear'")


class DataImputer:
    """Impute missing values in an ml_features-shaped wide table."""

    # ------------------------------------------------------------------ #
    # Shared IO helpers (not imputation logic — safe to share)           #
    # ------------------------------------------------------------------ #

    def _load_and_split(self, data_path: str, skip_columns=None):
        """Load the feature table and split into numeric/categorical columns.

        Returns (df, numeric_cols, categorical_cols, skipped). Identifier columns
        are always excluded from imputation. Columns named in ``skip_columns``
        are ALSO excluded: they are neither imputed nor used as predictors by
        cross-column methods (KNN / iterative) — this prevents target leakage
        when prediction-target columns are passed in. Skipped columns pass
        through the output unchanged. ``skipped`` lists the skip_columns that
        were actually present in the table (for transparent reporting).
        """
        in_path = Path(data_path)
        if in_path.is_dir():
            in_path = in_path / "features.csv"
        if not in_path.exists():
            raise FileNotFoundError(f"data_path not found: {data_path}")
        df = pd.read_csv(in_path)
        skip = _coerce_skip(skip_columns)
        user_skip = [c for c in skip if c in df.columns]
        exclude = set(_IDENTIFIER_COLS) | set(user_skip)
        numeric_cols, categorical_cols = [], []
        for c in df.columns:
            if c in exclude:
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                numeric_cols.append(c)
            else:
                categorical_cols.append(c)
        return df, numeric_cols, categorical_cols, user_skip


    def _split_all_nan(self, result, cols):
        """Separate columns that are 100% NaN (cannot be modelled) from the rest."""
        truly, all_nan = [], []
        for c in cols:
            if int(result[c].isna().sum()) == len(result):
                all_nan.append(c)
            else:
                truly.append(c)
        return truly, all_nan

    def _write(self, result, report, out_dir, method_label, params):
        """Write the imputed features.csv and return a summary dict.

        The imputation method, params, and per-column report are returned in the
        response dict, keeping the deliverable to a single self-describing CSV
        (header + dtypes).
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Recompute final NaN counts per reported column.
        for r in report:
            col = r["column"]
            if col in result.columns and r["method"] != "drop_column":
                r["nan_after"] = int(result[col].isna().sum())

        features_csv = out_path / "features.csv"
        result.to_csv(features_csv, index=False)

        total_nan_before = sum(r["nan_before"] for r in report)
        total_nan_after = int(result.isna().sum().sum())
        return {
            "features_csv": str(features_csv),
            "method": method_label,
            "params": params,
            "rows_in": int(len(result)),
            "rows_out": int(len(result)),
            "cols_in": report_cols_in(result, report),
            "cols_out": int(result.shape[1]),
            "n_columns_imputed": sum(
                1 for r in report if r["method"] not in ("none", "skipped")),
            "total_nan_before": total_nan_before,
            "total_nan_after": total_nan_after,
            "data_status": "imputed+feature_engineered",
            "imputation_report": report,
        }

    # ------------------------------------------------------------------ #
    # Method 1 — median (numeric) / mode (categorical), per column       #
    # ------------------------------------------------------------------ #

    def impute_median(self, data_path: str, out_dir: str,
                      skip_columns=None) -> dict:
        """Median (numeric) / mode (categorical) per-column imputation.

        ``skip_columns`` are excluded entirely (no imputation, not used as
        predictors) and pass through unchanged — use this to keep prediction
        targets out of imputation and avoid leakage.
        """
        df, numeric_cols, categorical_cols, skipped = self._load_and_split(
            data_path, skip_columns)
        from sklearn.impute import SimpleImputer
        result = df.copy()
        report = []
        for c in numeric_cols + categorical_cols:
            n = int(df[c].isna().sum())
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": n, "nan_after": 0, "method": "none"})
            if n == 0:
                continue
            if c in numeric_cols:
                result[c] = SimpleImputer(strategy="median").fit_transform(result[[c]])
                report[-1]["method"] = "median"
            else:
                result[c] = SimpleImputer(strategy="most_frequent").fit_transform(
                    result[[c]]).ravel()
                report[-1]["method"] = "most_frequent"
        for c in skipped:
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": int(df[c].isna().sum()),
                           "nan_after": int(df[c].isna().sum()),
                           "method": "skipped"})
        return self._write(result, report, out_dir, "median",
                          {"skip_columns": list(skipped)})

    # ------------------------------------------------------------------ #
    # Method 2 — KNN on the numeric block; categorical -> mode           #
    # ------------------------------------------------------------------ #

    def impute_knn(self, data_path: str, out_dir: str, k: int = 5,
                   skip_columns=None) -> dict:
        """KNN imputation on the numeric block; categorical -> mode.

        ``skip_columns`` are excluded from the numeric block entirely (so they
        are neither imputed nor used as neighbours) and pass through unchanged.
        """
        df, numeric_cols, categorical_cols, skipped = self._load_and_split(
            data_path, skip_columns)
        from sklearn.impute import SimpleImputer
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import KNNImputer
        result = df.copy()
        report = []
        # Categorical columns -> mode.
        for c in categorical_cols:
            n = int(df[c].isna().sum())
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": n, "nan_after": 0, "method": "none"})
            if n == 0:
                continue
            result[c] = SimpleImputer(strategy="most_frequent").fit_transform(
                result[[c]]).ravel()
            report[-1]["method"] = "most_frequent(categorical)"
        # Numeric block -> KNN (skip_columns already excluded from numeric_cols).
        if numeric_cols:
            truly, all_nan = self._split_all_nan(result, numeric_cols)
            for c in all_nan:
                result[c] = result[c].fillna(0.0)
                report.append({"column": c, "dtype": str(df[c].dtype),
                               "nan_before": int(df[c].isna().sum()),
                               "nan_after": 0, "method": "constant(all_nan_fallback)"})
            if truly:
                sub = result[truly].astype(float).values
                sub = KNNImputer(n_neighbors=int(k)).fit_transform(sub)
                for i, c in enumerate(truly):
                    result[c] = sub[:, i]
                    report.append({"column": c, "dtype": str(df[c].dtype),
                                   "nan_before": int(df[c].isna().sum()),
                                   "nan_after": 0, "method": f"knn(k={k})"})
        for c in skipped:
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": int(df[c].isna().sum()),
                           "nan_after": int(df[c].isna().sum()),
                           "method": "skipped"})
        return self._write(result, report, out_dir, "knn",
                          {"k": int(k), "skip_columns": list(skipped)})

    # ------------------------------------------------------------------ #
    # Method 3 — iterative (model-based) on the numeric block; cat->mode #
    # ------------------------------------------------------------------ #

    def impute_model(self, data_path: str, out_dir: str,
                     estimator: str = "ert", random_state: int = 1412,
                     max_iter: int = 20, tol: float = 1e-3,
                     initial_strategy: str = "mean",
                     imputation_order: str = "ascending",
                     sample_posterior: bool = False,
                     n_nearest_features: int | None = None,
                     skip_columns=None) -> dict:
        """Iterative (model-based) imputation on the numeric block.

        Uses sklearn IterativeImputer. Each feature with missing values is
        modelled as a function of the other features, in an iterative
        round-robin.         Categorical columns use mode imputation.

        ``skip_columns`` are excluded from the numeric block entirely (so they
        are neither imputed nor used as predictors by the iterative model) and
        pass through unchanged — use this to keep prediction targets out of
        imputation and avoid leakage.

        Parameters
        ----------
        estimator : str
            Base estimator for IterativeImputer. One of 'ert' (ExtraTrees,
            default), 'rf' (RandomForest), 'bayesian' (BayesianRidge),
            'linear' (OLS).
        random_state : int
            Seed for reproducibility (estimator + imputer).
        max_iter : int
            Maximum imputation rounds. Higher = more chances to converge but
            slower. sklearn default 10; this skill defaults 20.
        tol : float
            Convergence tolerance on the imputed values between rounds.
            Lower = stricter convergence, more rounds. sklearn default 1e-3.
        initial_strategy : str
            How to fill missing values before the first round: 'mean',
            'median', 'most_frequent', or 'constant'. sklearn default 'mean'.
        imputation_order : str
            Order in which features are imputed: 'ascending', 'descending',
            'roman', 'arabic', or 'random'. sklearn default 'ascending'.
        sample_posterior : bool
            If True, sample the imputed values from the estimator's posterior
            (stochastic). If False, use the posterior mean (deterministic).
        n_nearest_features : int | None
            If set, model each feature using only its N nearest features
            (regularisation). None = use all features. sklearn default None.
        skip_columns : list | str | None
            Column name(s) to exclude from imputation and from use as predictors
            (e.g. prediction targets). Comma-separated string or list. Skipped
            columns pass through unchanged.
        """
        df, numeric_cols, categorical_cols, skipped = self._load_and_split(
            data_path, skip_columns)
        from sklearn.impute import SimpleImputer
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        result = df.copy()
        report = []
        # Categorical columns -> mode.
        for c in categorical_cols:
            n = int(df[c].isna().sum())
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": n, "nan_after": 0, "method": "none"})
            if n == 0:
                continue
            result[c] = SimpleImputer(strategy="most_frequent").fit_transform(
                result[[c]]).ravel()
            report[-1]["method"] = "most_frequent(categorical)"
        # Numeric block -> IterativeImputer.
        if numeric_cols:
            truly, all_nan = self._split_all_nan(result, numeric_cols)
            for c in all_nan:
                result[c] = result[c].fillna(0.0)
                report.append({"column": c, "dtype": str(df[c].dtype),
                               "nan_before": int(df[c].isna().sum()),
                               "nan_after": 0, "method": "constant(all_nan_fallback)"})
            if truly:
                sub = result[truly].astype(float).values
                est = _make_iterative_estimator(estimator, random_state)
                imp = IterativeImputer(
                    estimator=est, random_state=int(random_state),
                    max_iter=int(max_iter), tol=float(tol),
                    initial_strategy=initial_strategy,
                    imputation_order=imputation_order,
                    sample_posterior=bool(sample_posterior),
                    n_nearest_features=n_nearest_features)
                sub = imp.fit_transform(sub)
                for i, c in enumerate(truly):
                    result[c] = sub[:, i]
                    report.append({"column": c, "dtype": str(df[c].dtype),
                                   "nan_before": int(df[c].isna().sum()),
                                   "nan_after": 0,
                                   "method": f"iterative({estimator})"})
        for c in skipped:
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": int(df[c].isna().sum()),
                           "nan_after": int(df[c].isna().sum()),
                           "method": "skipped"})
        params = {
            "estimator": estimator,
            "max_iter": int(max_iter),
            "tol": float(tol),
            "initial_strategy": initial_strategy,
            "imputation_order": imputation_order,
            "sample_posterior": bool(sample_posterior),
            "n_nearest_features": n_nearest_features,
            "random_state": int(random_state),
            "skip_columns": list(skipped),
        }
        return self._write(result, report, out_dir, "model", params)


    # ------------------------------------------------------------------ #
    # Method 4 — MICE (multiple imputation by chained equations)        #
    # ------------------------------------------------------------------ #

    def impute_mice(self, data_path: str, out_dir: str,
                    num_datasets: int = 5, iterations: int = 10,
                    imputation_order: str = "ascending",
                    mean_match_candidates: int = 5,
                    mean_match_strategy: str = "normal",
                    random_state: int = 1412,
                    skip_columns=None) -> dict:
        """Multiple Imputation by Chained Equations (MICE) on the numeric block.

        Uses the `miceforest` package (LightGBM-backed chained equations). Each
        feature with missing values is modelled as a function of the other
        features in a round-robin for `iterations` rounds, repeated across
        `num_datasets` independently-seeded chains. This yields `m`
        (num_datasets) complete datasets so downstream modelling can pool
        estimates via Rubin's rules instead of trusting a single deterministic
        fill. Categorical columns use mode imputation.

        ``skip_columns`` are excluded from the numeric block entirely (so they
        are neither imputed nor used as predictors by the chained models) and
        pass through unchanged — use this to keep prediction targets out of
        imputation and avoid leakage.

        Parameters
        ----------
        num_datasets : int
            Number of independently-seeded imputed datasets `m` to produce.
            dataset 0 is written to ``features.csv``; datasets 1..m-1 are
            written to ``imputed_<i>.csv``.
        iterations : int
            Number of MICE rounds (chained-equation passes) per dataset.
        imputation_order : str
            Feature fill order: 'ascending', 'descending', 'roman', 'latin'.
        mean_match_candidates : int
            Number of candidate donor values drawn for predictive-mean
            matching per imputed cell (uncertainty regularisation).
        mean_match_strategy : str
            How candidate donors are sampled: 'normal', 'k_nearest', etc.
        random_state : int
            Seed for reproducibility (all chains + LightGBM).
        skip_columns : list | str | None
            Column name(s) to exclude from imputation and from use as
            predictors (e.g. prediction targets). Comma-separated string or
            list. Skipped columns pass through unchanged.
        """
        df, numeric_cols, categorical_cols, skipped = self._load_and_split(
            data_path, skip_columns)
        from sklearn.impute import SimpleImputer
        from miceforest import ImputationKernel
        result = df.copy()
        report = []
        # Categorical columns -> mode.
        for c in categorical_cols:
            n = int(df[c].isna().sum())
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": n, "nan_after": 0, "method": "none"})
            if n == 0:
                continue
            result[c] = SimpleImputer(strategy="most_frequent").fit_transform(
                result[[c]]).ravel()
            report[-1]["method"] = "most_frequent(categorical)"
        # Numeric block -> MICE (skip_columns already excluded from numeric_cols).
        if numeric_cols:
            truly, all_nan = self._split_all_nan(result, numeric_cols)
            for c in all_nan:
                result[c] = result[c].fillna(0.0)
                report.append({"column": c, "dtype": str(df[c].dtype),
                               "nan_before": int(df[c].isna().sum()),
                               "nan_after": 0, "method": "constant(all_nan_fallback)"})
            if truly:
                for c in truly:
                    report.append({"column": c, "dtype": str(df[c].dtype),
                                   "nan_before": int(df[c].isna().sum()),
                                   "nan_after": 0, "method": "mice"})
                sub = result[truly].astype(float)
                kernel = ImputationKernel(
                    sub, num_datasets=int(num_datasets),
                    random_state=int(random_state),
                    imputation_order=imputation_order,
                    mean_match_candidates=int(mean_match_candidates),
                    mean_match_strategy=mean_match_strategy)
                kernel.mice(iterations=int(iterations))
                m = int(num_datasets)
                out_dfs = []
                id_cols = [c for c in df.columns if c not in numeric_cols
                           and c not in categorical_cols and c not in skipped]
                for i in range(m):
                    comp = kernel.complete_data(dataset=i, iteration=-1).reset_index(
                        drop=True)
                    cat = result[categorical_cols].reset_index(drop=True)
                    out = pd.concat([comp, cat], axis=1)
                    if id_cols:
                        out = pd.concat(
                            [out, df[id_cols].reset_index(drop=True)], axis=1)
                    if skipped:
                        out = pd.concat(
                            [out, df[skipped].reset_index(drop=True)], axis=1)
                    out_dfs.append(out[df.columns])
                # dataset 0 -> primary features.csv (via _write for the report).
                summary = self._write(out_dfs[0], report, out_dir, "mice",
                                      self._mice_params(
                                          num_datasets, iterations, imputation_order,
                                          mean_match_candidates, mean_match_strategy,
                                          random_state, skipped))
                # datasets 1..m-1 -> extra CSVs for Rubin's-rules pooling.
                dataset_csvs = [summary["features_csv"]]
                for i in range(1, m):
                    p = Path(out_dir) / f"imputed_{i}.csv"
                    out_dfs[i].to_csv(p, index=False)
                    dataset_csvs.append(str(p))
                summary["n_datasets"] = m
                summary["dataset_csvs"] = dataset_csvs
                return summary
        # No numeric columns (or all all-NaN) -> fall back to writing the
        # mode-filled table once, with a single dataset.
        for c in skipped:
            report.append({"column": c, "dtype": str(df[c].dtype),
                           "nan_before": int(df[c].isna().sum()),
                           "nan_after": int(df[c].isna().sum()),
                           "method": "skipped"})
        summary = self._write(result, report, out_dir, "mice",
                              self._mice_params(
                                  num_datasets, iterations, imputation_order,
                                  mean_match_candidates, mean_match_strategy,
                                  random_state, skipped))
        summary["n_datasets"] = 1
        summary["dataset_csvs"] = [summary["features_csv"]]
        return summary

    @staticmethod
    def _mice_params(num_datasets, iterations, imputation_order,
                     mean_match_candidates, mean_match_strategy,
                     random_state, skipped):
        """Assemble the params dict returned in the MICE response."""
        return {
            "num_datasets": int(num_datasets),
            "iterations": int(iterations),
            "imputation_order": imputation_order,
            "mean_match_candidates": int(mean_match_candidates),
            "mean_match_strategy": mean_match_strategy,
            "random_state": int(random_state),
            "skip_columns": list(skipped),
        }


def report_cols_in(result, report):
    """Count input columns (those present in the report)."""
    return len({r["column"] for r in report})


def _coerce_skip(skip_columns):
    """Normalise skip_columns to a list of column names.

    Accepts None, a list, a comma-separated string, or a JSON-encoded list
    (as passed by an HTTP form body). Unknown / empty entries are dropped.
    """
    if not skip_columns:
        return []
    if isinstance(skip_columns, (list, tuple)):
        return [str(c).strip() for c in skip_columns if str(c).strip()]
    s = str(skip_columns).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(c).strip() for c in parsed if str(c).strip()]
    except Exception:
        pass
    return [p.strip() for p in s.split(",") if p.strip()]
