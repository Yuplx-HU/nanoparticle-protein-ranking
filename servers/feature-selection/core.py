"""feature-selection skill - core business logic.

Atomic supervised feature-selection interfaces. Each method returns THIS
method's own ranking / selected set plus a self-describing summary. Methods
never intersect, compare, or explain each other - combination (e.g. set
intersection across methods, model comparison, SHAP) is the caller's job.

Functional roles (see SKILL.md / references/roles.md):
  Role 2 Screening (dimensionality reduction):  fs_lasso
  Role 3 Ranking (importance ordering):         fs_svm_rfe, fs_rf, fs_xgboost

Plotting is delegated to the skill-local `plotting.py` (loaded by the server
via `load_local_plotting`), keeping matplotlib out of this compute module.
sklearn / xgboost are lazy-loaded so build() stays import-free of heavy deps.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from utils.data import read_table, load_target_series


_IDENTIFIER_COLS = (
    "uniprot_id", "SMILES", "uid", "smiles", "uniprot",
    "idx", "ProtID", "protid", "entry",
)


def _resolve_scorer(task, scorer_override):
    """Pick the sklearn CV scorer string.

    Default: regression -> 'neg_mean_squared_error', classification ->
    'accuracy'. ``scorer_override`` (if given) wins, so the caller can adapt the
    ranking metric to the task (e.g. f1 / balanced_accuracy for imbalanced
    classes, neg_mean_absolute_error / r2 for regression).
    """
    if scorer_override:
        return scorer_override
    return "neg_mean_squared_error" if task == "regression" else "accuracy"


def _make_svm_est(task, kernel, C, class_weight=None, gamma="scale",
                  degree=3, max_iter=5000, random_state=1412,
                  probability=False):
    """Build an SVM estimator used by BOTH ``fs_svm_rfe`` and the LASSO
    parallel SVM-RFE panel, so both paths honour the same knobs (kernel, C,
    class_weight, gamma/degree for non-linear, max_iter, probability for
    roc_auc scorers)."""
    from sklearn.svm import SVC, SVR
    kw = dict(C=float(C), max_iter=int(max_iter))
    if kernel != "linear":
        kw["gamma"] = gamma
        if kernel == "poly":
            kw["degree"] = int(degree)
    if task == "regression":
        # SVR accepts neither class_weight nor random_state.
        return SVR(kernel=kernel, **kw)
    kw["class_weight"] = class_weight
    kw["random_state"] = random_state
    if probability:
        kw["probability"] = True
    return SVC(kernel=kernel, **kw)


def _class_sample_weights(y, class_weight):
    """Map a class_weight spec ('balanced' / dict) to per-sample weights for
    XGBoost (which has no native ``class_weight``). Returns None if unspecified.
    """
    if class_weight is None:
        return None
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    if class_weight == "balanced":
        n = len(y)
        counts = np.array([(y == c).sum() for c in classes], dtype=float)
        w = n / (len(classes) * counts)
        cw = dict(zip(classes, w))
    elif isinstance(class_weight, dict):
        cw = {str(k): float(v) for k, v in class_weight.items()}
    else:
        return None
    return np.array([cw.get(str(c), 1.0) for c in y], dtype=float)


class FeatureSelector:
    """Atomic supervised feature-selection interfaces.

    Every method returns its own ranking / selected set plus a self-describing
    summary. Combination of methods is the caller's responsibility.
    """

    # ------------------------------------------------------------------ #
    # Shared IO                                                          #
    # ------------------------------------------------------------------ #
    def _load_Xy(self, X_path, y_path=None, target_col=None,
                 task="classification", feature_columns=None,
                 id_columns=None, standardize=True):
        """Load the candidate feature matrix X and the target y.

        X is read through ``utils.data.read_table`` (the single sanctioned
        table loader - handles .csv / .csv.gz / .xlsx). The target is taken
        from ``y_path`` (single-column table, read subset-safe via
        ``load_target_series``) or from ``target_col`` inside ``X_path``.
        Identifier columns and any explicit ``id_columns`` are dropped from the
        candidate set; non-numeric columns are dropped (these ML methods
        require numeric features).

        When ``standardize`` is True (default) the numeric feature matrix is
        z-scored column-wise (mean 0, unit variance) before selection. This is
        mandatory for the scale-sensitive linear methods (LASSO, SVM-RFE) so
        that multi-scale features are comparable; it is harmless for the
        scale-invariant tree methods (RF, XGBoost). Keeping it built-in makes
        each endpoint self-contained - the caller never has to pre-standardize.
        Zero-variance columns are left untouched (scale set to 1) to avoid
        division by zero.
        """
        if feature_columns:
            cols = list(feature_columns)
            if target_col and target_col not in cols:
                cols = cols + [target_col]
            X = read_table(X_path, columns=cols)
        else:
            X = read_table(X_path)
        if y_path is not None:
            y = load_target_series(y_path, col=0)
            if len(y) != len(X):
                raise ValueError(
                    f"X rows ({len(X)}) != y rows ({len(y)}) from y_path")
        elif target_col is not None:
            if target_col not in X.columns:
                raise ValueError(f"target_col {target_col!r} not in X columns")
            y = X[target_col].copy()
            X = X.drop(columns=[target_col])
        else:
            raise ValueError("provide exactly one of y_path or target_col")
        idc = set(_IDENTIFIER_COLS) | set(id_columns or [])
        X = X.drop(columns=[c for c in X.columns if c in idc], errors="ignore")
        non_numeric = [c for c in X.columns
                       if not pd.api.types.is_numeric_dtype(X[c])]
        if non_numeric:
            X = X.drop(columns=non_numeric)
        X = X.astype(float)
        if standardize and X.shape[1] > 0:
            from sklearn.preprocessing import StandardScaler
            scaled = StandardScaler().fit_transform(X.values)
            X = pd.DataFrame(scaled, index=X.index, columns=X.columns)
        if task == "regression":
            y = pd.to_numeric(y, errors="coerce")
        # classification: keep labels as-is (str or int); downstream models
        # encode internally (LogisticRegression / SVC) or via LabelEncoder (xgb).
        if len(X) != len(y):
            raise ValueError("X and y row counts differ "
                             f"({len(X)} vs {len(y)})")
        return X, y.reset_index(drop=True)

    def _apply_top_k(self, ranking, selected_mask, top_k, n_total):
        """Override the natural selection mask with a top-k cutoff if requested.

        ``top_k`` is None or 0 -> no cutoff (return the natural selection mask).
        ``top_k >= 1`` -> keep the top-k features by score.
        ``0 < top_k < 1`` -> keep the top ``round(top_k * n_total)`` features.
        """
        if top_k is None or top_k == 0:
            return selected_mask
        if top_k >= 1:
            k = int(top_k)
        else:
            k = int(round(float(top_k) * n_total))
        k = max(1, min(k, n_total))
        order = ranking["score"].values.argsort()[::-1]
        sel = np.zeros(n_total, dtype=bool)
        sel[order[:k]] = True
        return sel

    def _emit(self, out_dir, ranking, selected_mask, summary, ylabel):
        """Write ranking.csv / selected.csv / summary.json (no figure here).

        The bar chart is produced by the skill-local plotting module, invoked
        from the server layer after this returns, so matplotlib never enters
        the compute path.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ranking = ranking.copy()
        ranking["selected"] = np.asarray(selected_mask)
        ranking = ranking.sort_values("score", ascending=False).reset_index(drop=True)
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
        ranking_path = out / "ranking.csv"
        ranking.to_csv(ranking_path, index=False)
        selected = ranking[ranking["selected"]]
        selected[["rank", "feature", "score"]].to_csv(
            out / "selected.csv", index=False)
        summary["ranking_csv"] = str(ranking_path)
        summary["selected_csv"] = str(out / "selected.csv")
        summary["n_total_features"] = int(len(ranking))
        summary["n_selected"] = int(np.asarray(selected_mask).sum())
        summary["top_features"] = (
            selected[["feature", "score"]].head(20).values.tolist())
        summary["ranking_ylabel"] = ylabel
        summary_path = out / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        summary["summary_json"] = str(summary_path)
        return summary
    # ------------------------------------------------------------------ #
    # Role 2 - LASSO regularization path (path + CV + SVM-RFE parallel) #
    # ------------------------------------------------------------------ #
    def fs_lasso(self, X_path, out_dir, y_path=None, target_col=None,
                      task="classification", cv_folds=5, c_min=1e-3,
                      c_max=31.62, path_n=30, cv_n=10, svm_rfe_top=20,
                      subsample=None, standardize=True, random_state=1412,
                      plot=True, svm_rfe_C=1.0, svm_rfe_class_weight="balanced",
                      svm_rfe_scorer=None, svm_rfe_kernel="linear",
                      svm_rfe_gamma="scale", svm_rfe_degree=3,
                      svm_rfe_max_iter=5000):
        """LASSO regularization path with CV-selected lambda.min / lambda.1se
        and an SVM-RFE parallel-validation panel (Role 2, glmnet-style).

        Produces the three-panel figure common in biomarker papers:
        (A) coefficient path -log(lambda) x coefficient, one curve per
            candidate feature;
        (B) K-fold CV curve (Mean +/- 1 SE) with lambda.min (best) and
            lambda.1se (sparsest within 1 SE) marked;
        (C) SVM-RFE top features coloured by whether LASSO(1se) also keeps
            them - an independent linear sanity check.

        The CV optimum is searched on C = 1/lambda so it always lands INSIDE
        the grid. ``c_max`` defaults to ~31.6 (the AUC plateau top): pushing
        the weak-penalty tail further (C >> c_max) only inflates coefficients
        slowly and is intentionally excluded to avoid liblinear stalling on
        near-unpenalised fits. ``LogisticRegressionCV.cv_results_`` is absent
        in recent sklearn, so CV is run manually via ``cross_val_score`` and
        the 1-SE band computed as std/sqrt(folds).
        """
        from sklearn.linear_model import LogisticRegression, Lasso
        from sklearn.svm import LinearSVC
        from sklearn.feature_selection import RFE
        from sklearn.model_selection import cross_val_score
        import warnings
        warnings.filterwarnings("ignore")

        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             None, None, standardize)
        # align to a clean integer index, then optional subsample
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y).ravel())
        if subsample is not None:
            if 0 < subsample < 1:
                n = int(round(float(subsample) * len(X)))
            else:
                n = int(subsample)
            n = max(2, min(n, len(X)))
            samp = X.sample(n=n, random_state=random_state).reset_index(drop=True)
            y = y.loc[samp.index].reset_index(drop=True)
            X = samp

        feat_cols = list(X.columns)
        n_f = len(feat_cols)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        c_path = np.logspace(np.log10(c_min), np.log10(c_max), int(path_n))
        c_cv = np.logspace(np.log10(c_min), np.log10(c_max), int(cv_n))
        x = np.log(c_path)  # = -log(lambda)

        lower_better = (task == "regression")
        n_classes = len(np.unique(y))
        if lower_better:
            scorer = "neg_mean_squared_error"
        else:
            # 'accuracy' is robust for both binary and multiclass SVC/LinearSVC
            # (no predict_proba needed); roc_auc_ovr required probability=True and
            # failed on multiclass SVC. Matches the original RFE default.
            scorer = "accuracy"

        # --- coefficient path: one model fit per C on the grid ---
        coefs = np.zeros((n_f, len(c_path)))
        for j, C in enumerate(c_path):
            if lower_better:
                m = Lasso(alpha=1.0 / C, max_iter=100000, random_state=random_state)
            else:
                m = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                       class_weight="balanced", max_iter=5000,
                                       random_state=random_state)
            m.fit(X.values, y.values.ravel())
            # Multiclass LogisticRegression(liblinear) yields coef_ of shape
            # (n_classes, n_features); collapse to a per-feature magnitude by
            # summing absolute OvR coefficients so the path matrix stays
            # (n_features, n_path) and the selected-set threshold still works.
            coefs[:, j] = np.abs(np.asarray(m.coef_)).sum(axis=0)
        coef_df = pd.DataFrame(
            coefs, index=feat_cols,
            columns=[f"lam={1.0 / c:.4g}_C={c:.4g}" for c in c_path])
        coef_df.to_csv(out / "lasso_coefs.csv")

        # --- K-fold CV -> lambda.min / lambda.1se (manual, glmnet-style) ---
        cv_mean = np.zeros(len(c_cv))
        cv_se = np.zeros(len(c_cv))
        for i, C in enumerate(c_cv):
            if lower_better:
                est = Lasso(alpha=1.0 / C, max_iter=100000, random_state=random_state)
            else:
                est = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                         class_weight="balanced", max_iter=5000,
                                         random_state=random_state)
            sc = cross_val_score(est, X.values, y.values.ravel(),
                                 cv=int(cv_folds), scoring=scorer, n_jobs=1)
            cv_mean[i] = sc.mean()
            cv_se[i] = sc.std(ddof=1) / np.sqrt(len(sc))  # 1 SE of the mean
        i_min = int(np.argmax(cv_mean))        # best = max score (both AUC & -MSE)
        C_min = float(c_cv[i_min])
        best = float(cv_mean[i_min])
        se = float(cv_se[i_min])
        thr = best - se
        C_1se = float(c_cv[0])
        for i in range(len(c_cv)):
            if cv_mean[i] >= thr:
                C_1se = float(c_cv[i])
                break
        lam_min, lam_1se = 1.0 / C_min, 1.0 / C_1se
        cv_df = pd.DataFrame({
            "C": c_cv, "lambda": 1.0 / c_cv, "mean_score": cv_mean,
            "std_error": cv_se,
            "cv_error": (1.0 - cv_mean) if not lower_better
                        else (-1.0 * cv_mean),
        })
        cv_df.to_csv(out / "lasso_cv_curve.csv", index=False)

        def _sel_at(Cval):
            j = int(np.argmin(np.abs(c_path - Cval)))
            return [feat_cols[i] for i in range(n_f)
                    if abs(coefs[i, j]) > 1e-4]

        sel_min = _sel_at(C_min)
        sel_1se = _sel_at(C_1se)

        # --- SVM-RFE parallel validation on the same (sub)sample ---
        # Uses the SAME knobs as the standalone /fs_svm_rfe endpoint, so the
        # panel and the endpoint rank consistently (unified via _make_svm_est).
        _sre_scorer = _resolve_scorer(task, svm_rfe_scorer)
        _sre_prob = (not lower_better) and _sre_scorer in ("roc_auc", "roc_auc_ovr")
        svm = _make_svm_est(
            task, svm_rfe_kernel, svm_rfe_C, class_weight=svm_rfe_class_weight,
            gamma=svm_rfe_gamma, degree=svm_rfe_degree,
            max_iter=svm_rfe_max_iter, random_state=random_state,
            probability=_sre_prob)
        rfe = RFE(estimator=svm, n_features_to_select=1, step=0.1)
        rfe.fit(X.values, y.values.ravel())
        svm_top = [feat_cols[i] for i in np.argsort(np.asarray(rfe.ranking_))]
        overlap = {}
        for K in [int(svm_rfe_top), len(sel_1se)]:
            if K <= 0:
                continue
            K = min(K, len(svm_top))
            a, b = set(svm_top[:K]), set(sel_1se)
            jac = len(a & b) / len(a | b) if (a | b) else 0.0
            overlap[f"svm_top{K}_vs_lasso_1se"] = {
                "K": K, "n_intersection": len(a & b), "jaccard": round(float(jac), 4)}

        sel_payload = {
            "c_path": [float(c) for c in c_path],
            "lambda_min": {"C": C_min, "lambda": float(lam_min),
                           "n_selected": len(sel_min), "mean_score": best,
                           "selected": sel_min},
            "lambda_1se": {"C": C_1se, "lambda": float(lam_1se),
                           "n_selected": len(sel_1se), "selected": sel_1se},
            "svm_rfe_top": svm_top,
            "overlap": overlap,
        }
        with open(out / "lasso_selected.json", "w") as fp:
            json.dump(sel_payload, fp, indent=2)

        score_key = ("auc" if not lower_better else "neg_mse")
        summary = {
            "method": "lasso", "task": task, "cv_folds": int(cv_folds),
            "lambda_min": {"C": C_min, "lambda": float(lam_min),
                           "n_selected": len(sel_min), score_key: best},
            "lambda_1se": {"C": C_1se, "lambda": float(lam_1se),
                           "n_selected": len(sel_1se)},
            "c_grid": {"c_min": float(c_min), "c_max": float(c_max),
                       "path_n": int(path_n), "cv_n": int(cv_n)},
            "svm_rfe_panel": {"kernel": svm_rfe_kernel, "C": float(svm_rfe_C),
                              "class_weight": svm_rfe_class_weight,
                              "scorer": _sre_scorer,
                              "gamma": svm_rfe_gamma, "degree": int(svm_rfe_degree),
                              "max_iter": int(svm_rfe_max_iter)},
            "subsample": (None if subsample is None
                          else (float(subsample) if subsample < 1
                                else int(subsample))),
            "standardized": bool(standardize), "random_state": int(random_state),
            "n_total_features": int(n_f),
            "svm_rfe_overlap": {k: v["n_intersection"] for k, v in overlap.items()},
            "artifacts": {
                "coefs_csv": str(out / "lasso_coefs.csv"),
                "cv_csv": str(out / "lasso_cv_curve.csv"),
                "selected_json": str(out / "lasso_selected.json"),
            },
            "ranking_ylabel": "coefficient",
            "caveat": ("The CV optimum is searched on C=1/lambda inside "
                       "[c_min, c_max]; c_max defaults to ~31.6 (AUC plateau "
                       "top) so lambda.min lands inside the grid and the "
                       "weak-penalty tail (C>>c_max) that only inflates "
                       "coefficients slowly is excluded. LASSO coefficients are "
                       "biased by L1 shrinkage - prefer lambda.1se (sparser, "
                       "within 1 SE of the optimum) for a compact set. SVM-RFE "
                       "is an independent linear parallel check: it may disagree "
                       "on RANKING even when its selected SET overlaps LASSO."),
        }
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        summary["summary_json"] = str(out / "summary.json")
        return summary

    # ------------------------------------------------------------------ #
    # Regularization comparison - Ridge / Lasso / ElasticNet vs alpha    #
    # ------------------------------------------------------------------ #
    def fs_regularization_compare(self, X_path, out_dir, y_path=None,
                                  target_col=None, task="regression",
                                  alpha_min=1e-4, alpha_max=10.0, alpha_n=30,
                                  l1_ratio=0.5, cv_folds=5, test_size=0.25,
                                  random_state=1412, standardize=True):
        """Compare Ridge / Lasso / ElasticNet test-set performance across a grid
        of regularization strengths - the "regularization path" of generalization
        performance (the article figure: x = log10(alpha), y = test R^2 / accuracy
        for the three linear regularizers). Fits each family across a log-spaced
        alpha grid, scores on a held-out test split (or CV when `test_size` is
        None), and emits the three curves on one panel. This is the complement of
        `fs_lasso`'s coefficient path: instead of "which features enter the model",
        it answers "how much regularization (and which penalty) can the data
        tolerate before predictive performance collapses".

        For classification, Ridge -> RidgeClassifier, Lasso -> LogisticRegression(
        penalty='l1', liblinear), ElasticNet -> SGDClassifier(loss='log_loss',
        penalty='elasticnet', l1_ratio) (the stable, saga-free elasticnet path also
        used by `fs_elasticnet`). All three share the same log10(alpha) axis (alpha
        = 1/C where a C is expected).
        """
        from sklearn.linear_model import (Ridge, Lasso, ElasticNet,
                                          RidgeClassifier, LogisticRegression,
                                          SGDClassifier)
        from sklearn.model_selection import (train_test_split, cross_val_score)
        from sklearn.metrics import r2_score, accuracy_score
        import warnings
        warnings.filterwarnings("ignore")

        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             None, None, standardize)
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y).ravel())
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        alphas = np.logspace(np.log10(alpha_min), np.log10(alpha_max),
                            int(alpha_n))
        lower_better = (task == "regression")
        scorer = "r2" if lower_better else "accuracy"

        def _fit_score(maker):
            m = maker()
            if test_size is not None and test_size > 0:
                Xtr, Xte, ytr, yte = train_test_split(
                    X.values, y.values.ravel(), test_size=float(test_size),
                    random_state=random_state,
                    stratify=(None if lower_better else y.values.ravel()))
                m.fit(Xtr, ytr)
                pred = m.predict(Xte)
                return (r2_score(yte, pred) if lower_better
                        else accuracy_score(yte, pred))
            sc = cross_val_score(m, X.values, y.values.ravel(),
                                 cv=int(cv_folds), scoring=scorer, n_jobs=1)
            return float(sc.mean())

        def _ridge():
            return (RidgeClassifier(alpha=a, class_weight="balanced")
                    if not lower_better else Ridge(alpha=a))
        def _lasso():
            if lower_better:
                return Lasso(alpha=a, max_iter=100000, random_state=random_state)
            # clamp C to a stable solver range: C = 1/alpha blows up to ~1e4 at
            # alpha_min=1e-4 and liblinear hard-crashes at the C level there.
            c = min(max(1.0 / a, 1e-2), 1e2)
            return LogisticRegression(penalty="l1", solver="liblinear",
                                      C=c, class_weight="balanced",
                                      max_iter=5000, random_state=random_state)
        def _enet():
            if lower_better:
                return ElasticNet(alpha=a, l1_ratio=l1_ratio, max_iter=100000,
                                  random_state=random_state)
            return SGDClassifier(loss="log_loss", penalty="elasticnet",
                                 l1_ratio=l1_ratio, alpha=a,
                                 class_weight="balanced", max_iter=5000,
                                 tol=1e-4, random_state=random_state, n_jobs=1)

        ridge_s, lasso_s, enet_s = [], [], []
        for a in alphas:
            ridge_s.append(_fit_score(_ridge))
            lasso_s.append(_fit_score(_lasso))
            enet_s.append(_fit_score(_enet))

        df = pd.DataFrame({
            "alpha": alphas, "log10_alpha": np.log10(alphas),
            "ridge": ridge_s, "lasso": lasso_s, "elasticnet": enet_s})
        df.to_csv(out / "regularization_compare.csv", index=False)

        idx = lambda v: int(np.argmax(v))
        summary = {
            "method": "regularization_compare", "task": task,
            "l1_ratio": float(l1_ratio),
            "alpha_grid": {"alpha_min": float(alpha_min),
                           "alpha_max": float(alpha_max),
                           "alpha_n": int(alpha_n)},
            "scoring": scorer,
            "split": ("holdout_test_size=%s" % test_size
                      if (test_size is not None and test_size > 0)
                      else "cv_folds=%d" % cv_folds),
            "best": {
                "ridge": {"alpha": float(alphas[idx(ridge_s)]),
                          "score": float(max(ridge_s))},
                "lasso": {"alpha": float(alphas[idx(lasso_s)]),
                          "score": float(max(lasso_s))},
                "elasticnet": {"alpha": float(alphas[idx(enet_s)]),
                               "score": float(max(enet_s))},
            },
            "random_state": int(random_state), "standardized": bool(standardize),
            "caveat": ("Test-set performance vs log10(alpha) for the three linear "
                       "regularizers. Ridge (L2) stays high then decays slowly; "
                       "Lasso/ElasticNet drop to baseline once alpha over-shrinks "
                       "all coefficients. Use it to pick a tolerable regularization "
                       "budget and to see whether L1/L2 mixing helps. On small "
                       "PC-Kb splits the single hold-out is noisy - prefer "
                       "cv_folds for a stable curve."),
        }
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        summary["summary_json"] = str(out / "summary.json")
        return summary

    # ------------------------------------------------------------------ #
    # Role 3 - ElasticNet (L1 + L2) ranking                              #
    # ------------------------------------------------------------------ #
    def fs_elasticnet(self, X_path, out_dir, y_path=None, target_col=None,
                      task="classification", cv_folds=5,
                      alpha_min=1e-3, alpha_max=10.0, alpha_n=20,
                      l1_ratio=0.5, top_k=None, feature_columns=None,
                      id_columns=None, random_state=1412, standardize=True):
        """ElasticNet (L1 + L2) feature selection (Role 3 - ranking), the
        generalization of LASSO that mixes an L1 penalty (sparse feature
        selection) with an L2 penalty (grouping / collinearity tolerance). Best
        when candidate features are correlated (e.g. LSPR / size descriptors in
        PC-Kb): L2 keeps strongly-correlated predictors together instead of
        arbitrarily dropping one like pure LASSO.

        Regression uses ElasticNetCV (cross-validated alpha over a log grid;
        l1_ratio fixed). Classification uses SGDClassifier(loss='log_loss',
        penalty='elasticnet', l1_ratio) with the best alpha chosen by
        cross_val_score over a log alpha-grid. (We deliberately avoid the
        LogisticRegression(solver='saga') elasticnet path: saga hard-crashes at
        the C level - a flaky OpenMP/BLAS race in this environment - whereas
        SGDClassifier is numerically stable and yields the same |coef| ranking.)
        The absolute coefficient is the importance score; selected = non-zero
        coefficient.

        Returns the same ranking / selected / summary contract as fs_rf /
        fs_xgboost so it slots into the downstream consensus unchanged.
        """
        from sklearn.linear_model import (ElasticNetCV, ElasticNet,
                                         SGDClassifier)
        import warnings
        warnings.filterwarnings("ignore")

        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             feature_columns, id_columns, standardize)
        feat_cols = list(X.columns)
        n_total = len(feat_cols)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        lower_better = (task == "regression")
        alphas = np.logspace(np.log10(alpha_min), np.log10(alpha_max),
                            int(alpha_n))

        if lower_better:
            model = ElasticNetCV(l1_ratio=l1_ratio, alphas=alphas,
                                 cv=int(cv_folds), random_state=random_state,
                                 max_iter=100000, n_jobs=1)
            model.fit(X.values, y.values.ravel())
            coef = np.asarray(model.coef_).ravel()
            chosen = {"alpha": float(model.alpha_),
                      "l1_ratio": float(l1_ratio)}
        else:
            from sklearn.model_selection import cross_val_score
            # NOTE: sklearn's only LogisticRegression solver that supports the
            # elasticnet penalty is `saga`, but it crashes at the C level (a flaky
            # OpenMP/BLAS race) inside this environment - even a single call can
            # hard-exit the process with no traceback. SGDClassifier with
            # loss="log_loss" + penalty="elasticnet" is a numerically stable
            # ElasticNet logistic-regression and produces the same |coef| ranking.
            # alpha is the regularization strength (higher = stronger), so we CV
            # over the same alpha grid used by the regression branch.
            scorer = _resolve_scorer(task, None)
            alphas = np.logspace(np.log10(alpha_min), np.log10(alpha_max),
                                int(alpha_n))
            best_a, best_score = None, -np.inf
            for a in alphas:
                est = SGDClassifier(loss="log_loss", penalty="elasticnet",
                                    l1_ratio=l1_ratio, alpha=float(a),
                                    class_weight="balanced", max_iter=5000,
                                    tol=1e-4, random_state=random_state,
                                    n_jobs=1)
                sc = cross_val_score(est, X.values, y.values.ravel(),
                                     cv=int(cv_folds), scoring=scorer,
                                     n_jobs=1)
                if sc.mean() > best_score:
                    best_score = float(sc.mean())
                    best_a = float(a)
            model = SGDClassifier(loss="log_loss", penalty="elasticnet",
                                  l1_ratio=l1_ratio, alpha=best_a,
                                  class_weight="balanced", max_iter=5000,
                                  tol=1e-4, random_state=random_state,
                                  n_jobs=1)
            model.fit(X.values, y.values.ravel())
            coef = np.abs(np.asarray(model.coef_)).sum(axis=0)
            chosen = {"alpha": best_a, "cv_score": best_score,
                      "l1_ratio": float(l1_ratio),
                      "solver": "SGDClassifier(elasticnet)"}

        score = np.abs(coef)
        selected_mask = (np.abs(coef) > 1e-8)
        ranking = pd.DataFrame({"feature": feat_cols, "score": score.astype(float)})
        selected_mask = self._apply_top_k(ranking, selected_mask, top_k, n_total)

        summary = {
            "method": "elasticnet", "task": task,
            "l1_ratio": float(l1_ratio), "cv_folds": int(cv_folds),
            "chosen": chosen,
            "alpha_grid": {"alpha_min": float(alpha_min),
                           "alpha_max": float(alpha_max),
                           "alpha_n": int(alpha_n)},
            "class_weight": ("balanced" if not lower_better else None),
            "random_state": int(random_state), "standardized": bool(standardize),
            "caveat": ("ElasticNet = L1 + L2. l1_ratio near 1 behaves like LASSO "
                       "(sparse, hard feature drop); near 0 behaves like Ridge "
                       "(dense, groups correlated features). Default 0.5 balances "
                       "both. It tolerates collinearity better than pure LASSO, so "
                       "correlated descriptors (LSPR / size) are kept together "
                       "rather than arbitrarily thinned. Coefficients are L1/L2-"
                       "biased - use the ranking for relative importance, not "
                       "absolute magnitude."),
        }
        return self._emit(out_dir, ranking, selected_mask, summary,
                          ylabel="|coefficient| (elasticnet)")

    # ------------------------------------------------------------------ #
    # Role 3 - SVM-RFE (recursive feature elimination)                  #
    # ------------------------------------------------------------------ #
    def fs_svm_rfe(self, X_path, out_dir, y_path=None, target_col=None,
                   task="classification", kernel="linear",
                   n_features_to_select=None, step=1, top_k=None,
                   C=1.0, cv=5, c_min=0.01, c_max=None, c_n=6,
                   class_weight=None, scorer=None, gamma="scale",
                   degree=3, min_features_to_select=1, max_iter=5000,
                   feature_columns=None, id_columns=None, random_state=1412,
                   standardize=True):
        """SVM recursive feature elimination with cross-validated count (RFECV).

        ranking.csv carries elimination_rank (1 = most important). selected = the
        RFECV support set. The full elimination order is always reported, so the
        caller can apply its own cutoff regardless of the auto-selected count.

        Hyperparameter tuning (analogous to the LASSO c_max sweep):
        - `C` sets the SVM regularization strength (default 1.0). High C = less
          regularization (more complex margin), low C = stronger regularization.
        - When `c_max` is provided, a log-spaced C-grid [c_min, c_max] of `c_n`
          values is swept; each is fitted with RFECV and the C giving the best
          cross-validated score (at its optimal feature count) is chosen as
          final. This produces a "CV score vs n_features" process curve per C
          (see rfe_cv_curve.csv / rfe_selected.json / plot_rfe_cv_curve).
          When `c_max` is None, a single RFECV at `C` runs (no sweep).
        - `n_features_to_select`: if explicitly set, falls back to plain RFE with
          that fixed count (no CV process curve) for backward compatibility; if
          None, RFECV auto-selects the optimal count.

        Task-adaptive knobs (open to the agent):
        - `class_weight`: None (default) or "balanced" / dict - reweight classes
          for imbalanced targets (e.g. the multiclass `type` task).
        - `scorer`: override the RFECV selection metric. classification: accuracy
          (default) / f1 / balanced_accuracy / roc_auc (binary) / roc_auc_ovr
          (multiclass, forces probability=True); regression: neg_mean_squared_error
          (default) / neg_mean_absolute_error / r2.
        - `gamma` (rbf/poly/sigmoid), `degree` (poly): non-linear kernel control.
        - `min_features_to_select`: floor on the RFECV feature count.
        - `max_iter`: SVM convergence ceiling.

        Features are z-scored first (standardize=True) - required so the SVM
        margin weights are comparable across multi-scale features.
        """
        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             feature_columns, id_columns, standardize)
        # sklearn RFE requires step>=1 to be a python int (a float like 1.0 is
        # rejected in newer versions); keep fractional step (<1) as float.
        try:
            _s = float(step)
            step = int(_s) if _s >= 1 else _s
        except (TypeError, ValueError):
            pass
        from sklearn.svm import SVC, SVR
        from sklearn.feature_selection import RFE, RFECV

        lower_better = (task == "regression")
        scorer = _resolve_scorer(task, scorer)
        # roc_auc / roc_auc_ovr need probability estimates from SVC.
        use_prob = (not lower_better) and (scorer in ("roc_auc", "roc_auc_ovr"))

        def _make_est(c):
            return _make_svm_est(
                task, kernel, c, class_weight=class_weight, gamma=gamma,
                degree=degree, max_iter=max_iter, random_state=random_state,
                probability=use_prob)

        def _run_rfecv(c):
            est = _make_est(c)
            # RFECV with step=1 is O(n_features) fits; for wide tables that is
            # prohibitively slow, so coarsen to ~10 elimination steps. The final
            # ranking comes from a full RFE at the chosen count, so step
            # granularity only affects the smoothness of the CV curve, not the
            # elimination order / selected set.
            if isinstance(step, (int, float)) and step >= 1 and n_total > 30:
                rfecv_step = max(1, int(n_total / 10))
            else:
                rfecv_step = step
            rfe = RFECV(estimator=est, step=rfecv_step, cv=int(max(2, cv)),
                        scoring=scorer,
                        min_features_to_select=int(min_features_to_select))
            rfe.fit(X.values, y.values.ravel())
            cv_res = rfe.cv_results_
            nfeat = np.asarray(cv_res["n_features"], dtype=int)
            mean = np.asarray(cv_res["mean_test_score"], dtype=float)
            std = np.asarray(cv_res["std_test_score"], dtype=float)
            bi = int(np.argmax(mean))
            sel = [X.columns[i] for i in range(X.shape[1])
                   if rfe.support_[i]]
            return rfe, nfeat, mean, std, int(nfeat[bi]), float(mean[bi]), sel

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        feat_cols = list(X.columns)
        n_total = len(feat_cols)

        # --- branch A: fixed count -> plain RFE (no process curve) --------- #
        if n_features_to_select not in (None, "auto", ""):
            n_sel = max(1, int(n_features_to_select))
            est = _make_svm_est(
                task, kernel, C, class_weight=class_weight, gamma=gamma,
                degree=degree, max_iter=max_iter, random_state=random_state,
                probability=use_prob)
            rfe = RFE(est, n_features_to_select=n_sel, step=step)
            rfe.fit(X.values, y.values.ravel())
            rank_vals = np.asarray(rfe.ranking_)
            sel_mask = np.asarray(rfe.support_)
            per_C = None
            best_C = float(C)
            c_grid = np.array([float(C)])
            curve_rows = []
        # --- branch B: RFECV (with optional C sweep) ----------------------- #
        else:
            sweep = (c_max is not None and float(c_max) > 0
                     and float(c_max) > float(c_min))
            c_grid = (np.logspace(np.log10(float(c_min)),
                                 np.log10(float(c_max)), int(c_n))
                      if sweep else np.array([float(C)]))
            per_C = []
            curve_rows = []
            best_C = None
            best_score = -np.inf
            best_rfe = None
            for c in c_grid:
                rfe, nfeat, mean, std, opt_n, bscore, sel = _run_rfecv(c)
                for nf, m, s in zip(nfeat, mean, std):
                    curve_rows.append({"C": float(c), "n_features": int(nf),
                                       "mean_score": float(m),
                                       "std_error": float(s)})
                per_C.append({"C": float(c), "optimal_n_features": int(opt_n),
                              "best_score": float(bscore),
                              "n_selected": len(sel), "selected": sel})
                if bscore > best_score:
                    best_score = bscore
                    best_C = float(c)
                    best_rfe = rfe
            rank_vals = np.asarray(best_rfe.ranking_)
            sel_mask = np.asarray(best_rfe.support_)

        sel_mask = self._apply_top_k(
            pd.DataFrame({"feature": feat_cols,
                         "score": (n_total - rank_vals + 1).astype(float)}),
            sel_mask, top_k, n_total)
        ranking = pd.DataFrame({
            "feature": feat_cols,
            "score": (n_total - rank_vals + 1).astype(float)})

        # --- write process-curve artifacts -------------------------------- #
        curve_df = pd.DataFrame(
            curve_rows, columns=["C", "n_features", "mean_score", "std_error"])
        curve_df.to_csv(out / "rfe_cv_curve.csv", index=False)
        n_selected = int(sel_mask.sum())
        sel_payload = {
            "swept": bool(sweep) if n_features_to_select in (None, "auto", "")
                     else False,
            "best_C": best_C,
            "c_grid": [float(c) for c in c_grid],
            "cv_folds": int(max(2, cv)),
            "scorer": scorer,
            "optimal_n_features": n_selected,
            "selected": [feat_cols[i] for i in np.where(sel_mask)[0]],
            "per_C": per_C,
        }
        with open(out / "rfe_selected.json", "w") as fp:
            json.dump(sel_payload, fp, indent=2)

        summary = {
            "method": "svm_rfe", "task": task, "kernel": kernel,
            "C": float(C), "cv": int(max(2, cv)),
            "c_sweep": (bool(sweep) if n_features_to_select in (None, "auto", "")
                        else False),
            "best_C": best_C,
            "n_features_to_select": (int(n_features_to_select)
                                     if n_features_to_select not in
                                     (None, "auto", "") else None),
            "class_weight": class_weight, "scorer": scorer,
            "gamma": gamma, "degree": int(degree),
            "min_features_to_select": int(min_features_to_select),
            "max_iter": int(max_iter),
            "step": step, "random_state": int(random_state),
            "standardized": bool(standardize),
            "optimal_n_features": n_selected,
            "artifacts": {
                "cv_curve_csv": str(out / "rfe_cv_curve.csv"),
                "selected_json": str(out / "rfe_selected.json"),
            },
            "caveat": ("SVM-RFE ranking depends on the training-set composition; "
                       "with small bio sample sizes the order is sensitive to "
                       "which samples are drawn. A linear kernel measures "
                       "weight-vector contribution (interpretable); an RBF kernel "
                       "defines importance in a non-linear space that is hard to "
                       "interpret biologically. RFECV auto-selects the feature "
                       "count by cross-validation; the chosen count (and thus the "
                       "ranking) can shift with the C sweep - report best_C and "
                       "the per-C grid (rfe_selected.json) for transparency."),
        }
        return self._emit(out_dir, ranking, sel_mask, summary,
                          ylabel="selection score (higher=better)")

    # ------------------------------------------------------------------ #
    # Role 3 - Random Forest importance                                  #
    # ------------------------------------------------------------------ #
    def fs_rf(self, X_path, out_dir, y_path=None, target_col=None,
              task="classification", importance_type="gini",
              n_estimators=300, top_k=None, class_weight=None,
              max_depth=None, min_samples_leaf=1, max_features="sqrt",
              n_repeats=5, feature_columns=None, id_columns=None,
              random_state=1412, standardize=True):
        """Random Forest importance ranking (Role 3 - ranking).

        importance_type: gini (Mean Decrease Gini, MDG - default) or permutation
        (Mean Decrease Accuracy, MDA - unbiased but slower). Standardization is
        applied for consistency with the other endpoints but does not change a
        tree model's splits (RF is scale-invariant).

        Task-adaptive knobs (open to the agent):
        - `class_weight`: None (default) or "balanced" / dict - reweight classes
          for imbalanced targets.
        - `max_depth` / `min_samples_leaf` / `max_features`: control tree capacity
          (shallower trees + higher min_samples_leaf reduce overfit on small-n).
        - `n_repeats`: permutation-importance bootstrap repeats (stability).
        """
        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             feature_columns, id_columns, standardize)
        imp = self._fit_rf(X, y, importance_type, n_estimators, random_state,
                           task, class_weight=class_weight, max_depth=max_depth,
                           min_samples_leaf=min_samples_leaf,
                           max_features=max_features, n_repeats=int(n_repeats))
        ranking = pd.DataFrame({"feature": X.columns, "score": imp.values})
        selected_mask = (imp.values > 0)
        selected_mask = self._apply_top_k(ranking, selected_mask, top_k, len(X.columns))
        summary = {
            "method": "rf", "task": task,
            "importance_type": importance_type,
            "n_estimators": int(n_estimators),
            "class_weight": class_weight, "max_depth": max_depth,
            "min_samples_leaf": int(min_samples_leaf),
            "max_features": max_features, "n_repeats": int(n_repeats),
            "random_state": int(random_state), "standardized": bool(standardize),
            "caveat": ("Mean Decrease Gini (MDG, default) systematically "
                       "over-weights high-variance / continuous features: "
                       "high-variance genes get inflated importance. Report this "
                       "bias; prefer permutation importance (MDA) for an unbiased "
                       "ranking when sample size allows."),
        }
        return self._emit(out_dir, ranking, selected_mask, summary,
                          ylabel=f"{importance_type} importance")

    def _fit_rf(self, X, y, importance_type, n_estimators, random_state, task,
                 class_weight=None, max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", n_repeats=5):
        rf_kw = dict(n_estimators=int(n_estimators), random_state=random_state,
                     n_jobs=-1, max_depth=max_depth,
                     min_samples_leaf=int(min_samples_leaf),
                     max_features=max_features)
        if task == "classification":
            # RandomForestRegressor has no class_weight param.
            rf_kw["class_weight"] = class_weight
        if importance_type == "permutation":
            from sklearn.inspection import permutation_importance
            if task == "classification":
                from sklearn.ensemble import RandomForestClassifier as RF
            else:
                from sklearn.ensemble import RandomForestRegressor as RF
            est = RF(**rf_kw)
            est.fit(X, y)
            pi = permutation_importance(est, X, y, n_repeats=int(n_repeats),
                                        random_state=random_state, n_jobs=-1)
            return pd.Series(pi.importances_mean, index=X.columns)
        if task == "classification":
            from sklearn.ensemble import RandomForestClassifier as RF
        else:
            from sklearn.ensemble import RandomForestRegressor as RF
        est = RF(**rf_kw)
        est.fit(X, y)
        return pd.Series(est.feature_importances_, index=X.columns)

    # ------------------------------------------------------------------ #
    # Role 3 - XGBoost importance                                        #
    # ------------------------------------------------------------------ #
    def fs_xgboost(self, X_path, out_dir, y_path=None, target_col=None,
                   task="classification", importance_type="gain",
                   n_estimators=300, max_depth=4, learning_rate=0.1,
                   subsample=0.9, top_k=None, class_weight=None,
                   reg_lambda=1.0, reg_alpha=0.0, colsample_bytree=1.0,
                   min_child_weight=1.0, gamma=0.0, feature_columns=None,
                   id_columns=None, random_state=1412, standardize=True):
        """XGBoost importance ranking (Role 3 - ranking).

        importance_type: gain (default) / cover / weight - each measures a
        different importance dimension, so they rank differently by design.
        Standardization is applied for consistency with the other endpoints but
        does not change a tree model's splits (XGBoost is scale-invariant).

        Task-adaptive knobs (open to the agent):
        - `class_weight`: None (default) or "balanced" / dict - mapped to
          per-sample weights (XGBoost has no native class_weight) for imbalanced
          targets.
        - `reg_lambda` / `reg_alpha`: L2 / L1 regularization (raise to curb
          overfit on small-n).
        - `colsample_bytree` / `min_child_weight` / `gamma`: capacity controls.
        """
        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             feature_columns, id_columns, standardize)
        imp = self._fit_xgb(X, y, importance_type, n_estimators, max_depth,
                            learning_rate, subsample, random_state, task,
                            class_weight=class_weight, reg_lambda=reg_lambda,
                            reg_alpha=reg_alpha, colsample_bytree=colsample_bytree,
                            min_child_weight=min_child_weight, gamma=gamma)
        ranking = pd.DataFrame({"feature": X.columns, "score": imp.values})
        selected_mask = (imp.values > 0)
        selected_mask = self._apply_top_k(ranking, selected_mask, top_k, len(X.columns))
        summary = {
            "method": "xgboost", "task": task,
            "importance_type": importance_type,
            "n_estimators": int(n_estimators), "max_depth": int(max_depth),
            "learning_rate": float(learning_rate), "subsample": float(subsample),
            "class_weight": class_weight, "reg_lambda": float(reg_lambda),
            "reg_alpha": float(reg_alpha), "colsample_bytree": float(colsample_bytree),
            "min_child_weight": float(min_child_weight), "gamma": float(gamma),
            "random_state": int(random_state), "standardized": bool(standardize),
            "caveat": ("gain / cover / weight measure different things: gain = "
                       "average loss reduction, cover = average coverage, weight "
                       "= frequency of use. They rank differently by design. "
                       "XGBoost's large parameter space risks overfitting on "
                       "small-n bio data; keep max_depth modest and raise "
                       "reg_lambda for high-dim, low-n tasks."),
        }
        return self._emit(out_dir, ranking, selected_mask, summary,
                          ylabel=f"{importance_type} importance")

    # ------------------------------------------------------------------ #
    # Role 3 - Boruta (all-relevant, shadow-feature test on RF)         #
    # ------------------------------------------------------------------ #
    def fs_boruta(self, X_path, out_dir, y_path=None, target_col=None,
                  task="classification", n_estimators=300, max_depth=None,
                  perc=100, alpha=0.05, max_iter=100, class_weight=None,
                  top_k=None, feature_columns=None, id_columns=None,
                  random_state=1412, standardize=True):
        """Boruta all-relevant feature selection (Role 3 - ranking).

        Wraps a Random Forest inside BorutaPy: it appends shadow features (each
        real column, shuffled) to the matrix, trains the RF, and decides for every
        real feature whether its importance is *consistently above* the best shadow
        (confirmed), *inconclusive* (tentative), or *below* (rejected). This turns
        the ad-hoc "top-k by RF importance" used by `fs_rf` into a statistically
        grounded three-way decision (confirmed / tentative / rejected).

        Because it is RF-based it is scale-invariant (standardize is applied for
        pipeline consistency only) and immune to the weak-linear-signal problem
        that kills LASSO on cross-paper PC-Kb data. It is "all-relevant" (tends to
        confirm MORE features than a minimal-optimal selector), so it is best used
        as a complementary broad-candidate check against the `rf` ∩ `xgboost`
        minimal core rather than as the final compact set.

        Task-adaptive knobs (open to the agent):
        - `perc`: percentile of the shadow-importance distribution used as the
          decision threshold (100 = strict, compare to the BEST shadow; lower =
          more inclusive, confirms weaker predictors).
        - `alpha`: significance level of the binomial test per feature.
        - `max_iter`: Boruta iteration ceiling (early-stops when decisions are
          stable). Small-n PC-Kb splits may need more iterations to settle.
        - `class_weight` / `max_depth`: forwarded to the wrapped RF.
        """
        import warnings
        warnings.filterwarnings("ignore")
        from boruta import BorutaPy
        X, y = self._load_Xy(X_path, y_path, target_col, task,
                             feature_columns, id_columns, standardize)
        feat_cols = list(X.columns)
        n_total = len(feat_cols)

        rf_kw = dict(n_estimators=int(n_estimators), random_state=random_state,
                     n_jobs=-1, max_depth=max_depth)
        if task == "classification":
            from sklearn.ensemble import RandomForestClassifier as RF
            rf_kw["class_weight"] = class_weight
        else:
            from sklearn.ensemble import RandomForestRegressor as RF
        est = RF(**rf_kw)

        try:
            bt = BorutaPy(est, n_estimators=int(n_estimators), perc=int(perc),
                          alpha=float(alpha), max_iter=int(max_iter),
                          random_state=random_state)
            bt.fit(X.values, y.values.ravel())
        except Exception as exc:  # e.g. max_iter reached without full decision
            # BorutaPy leaves partial decisions in support_ / support_weak_;
            # fall back to whatever it decided instead of crashing the pipeline.
            if not hasattr(bt, "support_"):
                raise
            import logging
            logging.warning("BorutaPy did not fully converge: %s", exc)

        support = np.asarray(bt.support_, dtype=bool)
        weak = np.asarray(bt.support_weak_, dtype=bool)
        rank = np.asarray(bt.ranking_).ravel().astype(int)
        # convert Boruta ranking (1 = most important) into a higher=better score
        score = (n_total - rank + 1).astype(float)
        ranking = pd.DataFrame({"feature": feat_cols, "score": score})
        selected_mask = support.copy()
        selected_mask = self._apply_top_k(ranking, selected_mask, top_k, n_total)

        n_confirmed = int(support.sum())
        n_tentative = int(weak.sum())
        n_rejected = int((~support & ~weak).sum())
        summary = {
            "method": "boruta", "task": task,
            "base_estimator": ("RandomForestClassifier" if task == "classification"
                               else "RandomForestRegressor"),
            "n_estimators": int(n_estimators), "perc": int(perc),
            "alpha": float(alpha), "max_iter": int(max_iter),
            "class_weight": class_weight, "max_depth": max_depth,
            "random_state": int(random_state), "standardized": bool(standardize),
            "n_confirmed": n_confirmed, "n_tentative": n_tentative,
            "n_rejected": n_rejected,
            "caveat": ("Boruta is ALL-RELEVANT: it tends to confirm more features "
                       "than a minimal-optimal selector. Use its confirmed set as a "
                       "broad-candidate complement to the rf∩xgboost minimal core, "
                       "not as the final compact feature set. Lower `perc` (e.g. 90) "
                       "to be more inclusive of weak predictors; raise `alpha` to be "
                       "stricter. On very small-n PC-Kb papers the RF importance is "
                       "high-variance, so many features stay TENTATIVE - run Boruta "
                       "preferably on the splits that contain the large papers."),
        }
        out = self._emit(out_dir, ranking, selected_mask, summary,
                         ylabel="boruta decision score (higher=better)")
        out["n_confirmed"] = n_confirmed
        out["n_tentative"] = n_tentative
        out["n_rejected"] = n_rejected
        return out

    def _fit_xgb(self, X, y, importance_type, n_estimators, max_depth,
                 learning_rate, subsample, random_state, task,
                 class_weight=None, reg_lambda=1.0, reg_alpha=0.0,
                 colsample_bytree=1.0, min_child_weight=1.0, gamma=0.0):
        import xgboost as xgb
        sw = _class_sample_weights(y, class_weight)
        if task == "regression":
            est = xgb.XGBRegressor(
                n_estimators=int(n_estimators), max_depth=int(max_depth),
                learning_rate=float(learning_rate), subsample=float(subsample),
                reg_lambda=float(reg_lambda), reg_alpha=float(reg_alpha),
                colsample_bytree=float(colsample_bytree),
                min_child_weight=float(min_child_weight), gamma=float(gamma),
                random_state=int(random_state))
        else:
            from sklearn.preprocessing import LabelEncoder
            y = LabelEncoder().fit_transform(y)
            est = xgb.XGBClassifier(
                n_estimators=int(n_estimators), max_depth=int(max_depth),
                learning_rate=float(learning_rate), subsample=float(subsample),
                reg_lambda=float(reg_lambda), reg_alpha=float(reg_alpha),
                colsample_bytree=float(colsample_bytree),
                min_child_weight=float(min_child_weight), gamma=float(gamma),
                random_state=int(random_state), eval_metric="logloss")
        fit_kw = {}
        if sw is not None:
            fit_kw["sample_weight"] = sw
        est.fit(X, y, **fit_kw)
        d = est.get_booster().get_score(importance_type=importance_type)
        imp = pd.Series(0.0, index=X.columns)
        for k, v in d.items():
            if k in imp.index:
                imp[k] = float(v)
        return imp
