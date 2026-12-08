"""Covariate-shift diagnostics — business logic for the `covariate-shift` skill.

Detects and quantifies covariate shift in grouped tabular data (e.g. rows nested
in papers / batches / sites), attributes it to features, and estimates whether
collecting more samples can close it. Stateless: every method is a pure
function of its inputs. Heavy third-party libs (sklearn, matplotlib) are
imported lazily inside the functions that need them.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from utils.data import read_table


def _split_csv(v) -> list[str]:
    if not v:
        return []
    return [s.strip() for s in str(v).split(",") if s.strip()]


def _fs(name: str) -> str:
    """Filesystem-safe slug for a column/group name used in a figure filename."""
    import re
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")
    return s[:48] or "col"


class CovariateShiftAnalyzer:
    """Computes covariate-shift diagnostics on a grouped feature table."""

    # ---- shared helpers -------------------------------------------------
    def _load(self, input_csv, group_col, feature_cols, target_col=None,
              id_cols=None):
        feats = _split_csv(feature_cols) if isinstance(feature_cols, str) else list(feature_cols or [])
        if not feats:
            raise ValueError("feature_cols is required — pass a comma-separated "
                             "list of feature column names")
        cols = feats + [group_col] + ([target_col] if target_col else [])
        cols += _split_csv(id_cols) if isinstance(id_cols, str) else list(id_cols or [])
        df = read_table(input_csv, columns=cols)
        df = df.dropna(subset=[group_col])
        X = df[feats]
        groups = df[group_col].astype(str)
        y = df[target_col] if target_col else None
        return X, groups, y

    @staticmethod
    def _feature_kinds(X):
        cat = [c for c in X.columns if X[c].dtype == object]
        num = [c for c in X.columns if X[c].dtype != object]
        return cat, num

    @staticmethod
    def _design(X, cat, num):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        pre = ColumnTransformer([
            ("cat", Pipeline([("im", SimpleImputer(strategy="constant", fill_value="missing")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
            ("num", Pipeline([("im", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num),
        ])
        return pre.fit_transform(X)

    # ---- module: detect ------------------------------------------------
    def detect(self, input_csv, group_col, feature_cols, n_folds=5,
               random_state=1412):
        """Domain discriminator: how well features predict the group."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        X, groups, _ = self._load(input_csv, group_col, feature_cols)
        cat, num = self._feature_kinds(X)
        Z = self._design(X, cat, num)
        clf = RandomForestClassifier(n_estimators=200, random_state=int(random_state))
        acc = float(cross_val_score(clf, Z, groups, cv=int(n_folds)).mean())
        n_groups = int(groups.nunique())
        chance = 1.0 / n_groups
        majority = float(groups.value_counts(normalize=True).max())
        denom = max(1e-9, 1.0 - majority)
        shift_ratio = max(0.0, min(1.0, (acc - majority) / denom))
        verdict = "strong" if shift_ratio >= 0.8 else ("moderate" if shift_ratio >= 0.4 else "weak")
        return {
            "group_col": group_col, "n_groups": n_groups, "n_rows": int(len(X)),
            "n_features": int(X.shape[1]),
            "categorical_features": cat, "numeric_features": num,
            "group_accuracy": round(acc, 4), "chance": round(chance, 4),
            "majority_baseline": round(majority, 4),
            "shift_ratio": round(shift_ratio, 4),
            "verdict": verdict,
            "interpretation": (
                "high group_accuracy means feature values are nearly interchangeable "
                "with the group label => covariate shift is severe. Compare against "
                "majority_baseline (what an uninformative model scores), not chance."),
        }

    # ---- module: detect ------------------------------------------------
    def icc(self, input_csv, group_col, feature_cols):
        """Per-feature ICC: fraction of each numeric feature's variance explained
        by the group (univariate covariate shift)."""
        from sklearn.preprocessing import OneHotEncoder
        X, groups, _ = self._load(input_csv, group_col, feature_cols)
        cat, num = self._feature_kinds(X)
        P = OneHotEncoder(sparse_output=False, drop="first").fit_transform(
            groups.values.reshape(-1, 1))
        feats = []
        for c in num:
            x = pd.to_numeric(X[c], errors="coerce").values
            m = np.isfinite(x)
            if m.sum() < 8:
                feats.append({"feature": c, "icc": None, "n": int(m.sum())})
                continue
            Pm = np.column_stack([np.ones(int(m.sum())), P[m]])
            xm = x[m]
            coef, *_ = np.linalg.lstsq(Pm, xm, rcond=None)
            ss_res = float(np.sum((xm - Pm @ coef) ** 2))
            ss_tot = float(np.sum((xm - xm.mean()) ** 2))
            r2 = 0.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
            feats.append({"feature": c, "icc": round(r2, 4), "n": int(m.sum()),
                          "tag": "pure_group_proxy" if r2 >= 0.95 else ("mostly_group" if r2 >= 0.6 else "within_group")})
        feats.sort(key=lambda d: -(d["icc"] if d["icc"] is not None else -2))
        return {"group_col": group_col,
                "skipped_categorical_features": cat,
                "features": feats,
                "interpretation": "icc ~= 1 means the feature is (near) constant inside "
                                 "each group => it carries no within-group signal and is a "
                                 "group proxy. icc ~= 0 means it varies almost entirely "
                                 "within groups."}

    # ---- module: attribution ------------------------------------------
    def attribute(self, input_csv, group_col, feature_cols, n_folds=5,
                  random_state=1412):
        """Which features contribute most: single-feature group-classification
        accuracy, plus level-purity for categoricals."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        X, groups, _ = self._load(input_csv, group_col, feature_cols)
        cat, num = self._feature_kinds(X)
        majority = float(groups.value_counts(normalize=True).max())
        rows = []
        for c in cat:
            acc = float(cross_val_score(
                _single_feature_clf(c, kind="cat", rs=int(random_state)),
                X[[c]], groups, cv=int(n_folds)).mean())
            levels = X[c].fillna("<missing>")
            # papers-per-level purity
            purity = float((levels.to_frame().assign(__g=groups)
                            .groupby(c)["__g"].nunique().mean()))
            alloys = levels.to_frame().assign(__g=groups).groupby(c)["__g"].nunique()
            rows.append({"feature": c, "type": "categorical",
                         "group_accuracy": round(acc, 4),
                         "avg_groups_per_level": round(purity, 2),
                         "singleton_levels": int((alloys == 1).sum())})
        for c in num:
            acc = float(cross_val_score(
                _single_feature_clf(c, kind="num", rs=int(random_state)),
                X[[c]], groups, cv=int(n_folds)).mean())
            rows.append({"feature": c, "type": "numeric",
                         "group_accuracy": round(acc, 4)})
        rows.sort(key=lambda d: -d["group_accuracy"])
        return {"group_col": group_col, "majority_baseline": round(majority, 4),
                "features": rows,
                "interpretation": "features whose group_accuracy is far above "
                                 "majority_baseline are the strongest covariate-shift "
                                 "drivers (their distribution is group-specific)."}

    # ---- module: attribution ------------------------------------------
    def overlap(self, input_csv, group_col, feature_cols, k=5,
                random_state=1412):
        """Intuitive shift measure: fraction of a sample's k nearest neighbours
        that come from a DIFFERENT group. 0 = perfectly separated (shift), 1 =
        fully mixed (no shift)."""
        from sklearn.neighbors import NearestNeighbors
        X, groups, _ = self._load(input_csv, group_col, feature_cols)
        cat, num = self._feature_kinds(X)
        Z = self._design(X, cat, num)
        g = groups.values
        n = len(Z)
        k = max(2, min(int(k), n - 1))
        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Z)
        dist, idx = nn.kneighbors(Z)
        cross = []
        for i in range(n):
            neigh = idx[i][1:]  # drop self
            cross.append(float(np.mean(g[neigh] != g[i])))
        cross_frac = float(np.mean(cross))
        return {
            "group_col": group_col, "k": k, "n_rows": n,
            "cross_group_neighbor_fraction": round(cross_frac, 4),
            "interpretation": (
                "cross_group_neighbor_fraction ~ 0 => groups occupy disjoint regions "
                "(severe covariate shift). ~ 1 => feature distributions overlap across "
                "groups (little shift). 0.5 is a natural reference point."),
        }

    # ---- module: data-value -------------------------------------------
    def _learning_curve(self, input_csv, target_col, group_col, feature_cols,
                        ks, n_repeats, random_state):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X, groups, y = self._load(input_csv, group_col, feature_cols, target_col)
        if y is None:
            raise ValueError("target_col is required — pass the target column name")
        y = pd.to_numeric(y, errors="coerce").values
        m = np.isfinite(y)
        X, groups, y = X[m], groups[m], y[m]
        cat, num = self._feature_kinds(X)
        groups_u = np.array(sorted(groups.unique()))
        n = len(groups_u)
        if ks is None:
            ks = sorted(set(int(round(n * f)) for f in (0.4, 0.6, 0.8)))
            ks = [k for k in ks if k <= n - 2]  # keep >= 2 held-out groups for stability
        out = []
        for k in ks:
            k = int(k)
            if k >= n:
                continue
            r2s = []
            for _ in range(int(n_repeats)):
                rng = np.random.RandomState(int(random_state) + len(r2s))
                tr_p = rng.choice(groups_u, size=k, replace=False)
                te_p = np.array([p for p in groups_u if p not in set(tr_p)])
                tr = np.isin(groups.values, tr_p)
                te = np.isin(groups.values, te_p)
                from sklearn.pipeline import Pipeline
                m2 = Pipeline([
                    ("pre", _pre_pipeline(cat, num)),
                    ("m", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                        random_state=int(random_state)))])
                m2.fit(X[tr], y[tr])
                pred = m2.predict(X[te])
                ss = float(np.sum((y[te] - y[te].mean()) ** 2))
                r2 = 1.0 - float(np.sum((y[te] - pred) ** 2)) / ss if ss > 0 else np.nan
                r2s.append(r2)
            out.append({"train_groups": k, "heldout_groups": int(n - k),
                        "mean_r2": round(float(np.nanmean(r2s)), 4),
                        "std_r2": round(float(np.nanstd(r2s)), 4)})
        return {"target_col": target_col, "group_col": group_col,
                "total_groups": n, "curve": out}

    def learning_curve(self, input_csv, target_col, group_col, feature_cols,
                       n_repeats=20, random_state=1412):
        res = self._learning_curve(input_csv, target_col, group_col, feature_cols,
                                   None, n_repeats, random_state)
        res["interpretation"] = (
            "If mean_r2 stays flat or becomes MORE negative as train_groups grows, "
            "adding more same-distribution groups does NOT help cross-group "
            "prediction (structural covariate shift).")
        return res

    def sample_size(self, input_csv, target_col, group_col, feature_cols,
                    target_r2=0.0, n_repeats=20, random_state=1412):
        """Estimate how many groups (batches) are needed to reach a target
        cross-group R2, or report it unreachable by adding same-distribution data."""
        curve = self._learning_curve(input_csv, target_col, group_col, feature_cols,
                                     None, n_repeats, random_state)
        n = curve["total_groups"]
        xs = np.array([c["train_groups"] for c in curve["curve"]], dtype=float)
        ys = np.array([c["mean_r2"] for c in curve["curve"]], dtype=float)
        best = float(np.nanmax(ys))
        # fit R2 ~ intercept + slope * log(n) to extrapolate reachability
        xlog = np.log(xs)
        slope, intercept = np.polyfit(xlog, ys, 1)
        reachable = best >= float(target_r2)
        estimate = None
        if slope <= 0 and not reachable:
            verdict = "unreachable"
            note = ("cross-group R2 is flat or declining with more groups -> "
                    "collecting more same-distribution samples will NOT reach "
                    f"target_r2={target_r2}. The shift is structural: decouple "
                    "features from the group (within-group feature variation) or "
                    "use a group-robust target.")
        else:
            # extrapolate n to reach target_r2
            if abs(slope) < 1e-9:
                estimate = None
                verdict = "flat"
                note = "cross-group R2 not improving with more groups."
            else:
                n_need = float(np.exp((float(target_r2) - intercept) / slope))
                estimate = max(0, int(np.ceil(n_need)))
                verdict = "reachable" if estimate <= 500 else "beyond_500"
                note = (f"extrapolated groups needed ~= {estimate} to hit "
                        f"target_r2={target_r2}; treat as a rough upper bound.")
        return {"target_col": target_col, "group_col": group_col,
                "current_groups": n, "best_cross_group_r2": round(best, 4),
                "log_n_slope": round(slope, 4), "target_r2": float(target_r2),
                "verdict": verdict, "estimated_groups_needed": estimate, "note": note}

    # ---- module: visualization ----------------------------------------
    def _paper_axes(self, title, xlabel, ylabel, figsize=(7, 5)):
        """Publication-styled figure/axes (colorblind-safe, clean typography)."""
        from utils.plot import apply_publication_style, sanitize_label
        import matplotlib.pyplot as plt
        apply_publication_style()
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title(sanitize_label(title))
        ax.set_xlabel(sanitize_label(xlabel))
        ax.set_ylabel(sanitize_label(ylabel))
        return fig, ax

    def viz_embedding(self, input_csv, group_col, feature_cols, method="tsne",
                      out_dir="output/figures", random_state=1412):
        """2-D embedding (PCA / t-SNE) of the feature space coloured by group."""
        from utils.plot import save_figures, CB_PALETTE, sanitize_label
        import matplotlib.pyplot as plt
        X, groups, _ = self._load(input_csv, group_col, feature_cols)
        cat, num = self._feature_kinds(X)
        Z = self._design(X, cat, num)
        method = (method or "tsne").lower()
        if method == "pca":
            from sklearn.decomposition import PCA
            E = PCA(n_components=2, random_state=int(random_state)).fit_transform(Z)
            xl, yl = "PC1", "PC2"
            title = "Feature space PCA coloured by acquisition batch"
        else:
            from sklearn.manifold import TSNE
            perp = max(8, min(30, len(Z) // 4))
            E = TSNE(n_components=2, perplexity=perp, random_state=int(random_state),
                     init="pca").fit_transform(Z)
            xl, yl = "t-SNE 1", "t-SNE 2"
            title = "Feature space t-SNE coloured by acquisition batch"
        fig, ax = self._paper_axes(title, xl, yl, figsize=(8, 6.5))
        gs = sorted(groups.unique())
        for i, gp in enumerate(gs):
            m = groups.values == gp
            ax.scatter(E[m, 0], E[m, 1], s=26, edgecolors="none",
                       label=sanitize_label(gp), color=CB_PALETTE[i % len(CB_PALETTE)],
                       alpha=0.85)
        ax.legend(fontsize=9, bbox_to_anchor=(1.02, 1), loc="upper left",
                  title=sanitize_label(group_col), frameon=False)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        paths = save_figures(fig, out_dir, f"covshift_{method}_{_fs(group_col)}", ("png", "pdf", "svg"))
        return {"method": method, "group_col": group_col, "n_rows": int(len(X)),
                "figures": paths}

    def viz_attribution(self, input_csv, group_col, feature_cols, n_folds=5,
                        out_dir="output/figures", random_state=1412):
        """Horizontal bar chart: which features drive the covariate shift."""
        from utils.plot import save_figures, CB_PALETTE, sanitize_label
        import matplotlib.pyplot as plt
        rep = self.attribute(input_csv, group_col, feature_cols, n_folds=n_folds,
                             random_state=random_state)
        baseline = rep["majority_baseline"]
        feats = rep["features"][::-1]  # ascending -> largest at top
        names = [sanitize_label(f["feature"]) for f in feats]
        accs = [f["group_accuracy"] for f in feats]
        colors = [CB_PALETTE[0] if f["type"] == "numeric" else CB_PALETTE[1]
                  for f in feats]
        fig, ax = self._paper_axes(
            "Feature-level covariate shift",
            "single-feature group-classification accuracy", "feature", figsize=(6, 0.42*len(feats)+1.2))
        ax.barh(names, accs, color=colors, edgecolor="none")
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], color=CB_PALETTE[0], lw=6, label="numeric feature"),
            Line2D([0], [0], color=CB_PALETTE[1], lw=6, label="categorical feature"),
            Line2D([0], [0], color=CB_PALETTE[2], ls="--", lw=1.4,
                   label=f"uninformative baseline ({baseline:.0%})"),
        ]
        for i, v in enumerate(accs):
            ax.text(v + 0.015, i, f"{v:.0%}", va="center", fontsize=8)
        ax.set_xlim(0, 1.12)
        ax.legend(handles=legend_handles, loc="lower right", frameon=False)
        fig.tight_layout()
        paths = save_figures(fig, out_dir, f"covshift_attribution_{_fs(group_col)}", ("png", "pdf", "svg"))
        return {"group_col": group_col, "majority_baseline": round(baseline, 4),
                "figures": paths}

    def viz_learning_curve(self, input_csv, target_col, group_col, feature_cols,
                           target_r2=0.0, n_repeats=20, out_dir="output/figures",
                           random_state=1412):
        """Line-and-error plot: does cross-group prediction improve with more data?"""
        from utils.plot import save_figures, CB_PALETTE, sanitize_label
        import matplotlib.pyplot as plt
        curve = self._learning_curve(input_csv, target_col, group_col, feature_cols,
                                     None, int(n_repeats), int(random_state))
        xs = [c["train_groups"] for c in curve["curve"]]
        ys = [c["mean_r2"] for c in curve["curve"]]
        es = [c["std_r2"] for c in curve["curve"]]
        fig, ax = self._paper_axes(
            "Cross-group generalisation vs training groups",
            "number of training groups", "held-out-group R2", figsize=(6.5, 4.6))
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=5, capsize=3, lw=1.6,
                    color=CB_PALETTE[2], ecolor="0.6", elinewidth=1,
                    label="mean +/- std over random group splits")
        ax.axhline(0.0, color=CB_PALETTE[3], ls="--", lw=1.3, label="R2 = 0")
        if float(target_r2) != 0.0:
            ax.axhline(float(target_r2), color=CB_PALETTE[4], ls=":", lw=1.3,
                       label=f"target R2 = {float(target_r2):.2f}")
        ax.set_xticks(xs)
        ax.legend(loc="best", frameon=False)
        fig.tight_layout()
        paths = save_figures(fig, out_dir, f"covshift_learning_{_fs(target_col)}_{_fs(group_col)}", ("png", "pdf", "svg"))
        return {"target_col": target_col, "group_col": group_col, "figures": paths}


def _single_feature_clf(col, kind, rs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    if kind == "cat":
        steps = [("im", SimpleImputer(strategy="constant", fill_value="missing")),
                 ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    else:
        steps = [("im", SimpleImputer(strategy="median")),
                 ("sc", StandardScaler())]
    steps.append(("m", RandomForestClassifier(n_estimators=120, random_state=rs)))
    return Pipeline(steps)


def _pre_pipeline(cat, num):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    return ColumnTransformer([
        ("cat", Pipeline([("im", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
        ("num", Pipeline([("im", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
    ])