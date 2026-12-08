"""data-transformation — core business logic.

Three atomic capabilities missing from the existing EDA skills:
  * outlier_report  — IQR fences, Z-score flags, Shapiro-Wilk normality and
                      Grubbs outlier test per numeric column;
  * standardize     — min-max and/or z-score scaling of one numeric column;
  * discretize      — equal-width / equal-frequency / custom-edge binning.

Pure pandas/numpy/scipy; no endpoint logic lives here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


class DataTransformer:
    @staticmethod
    def _load(data_path: str, columns=None):
        p = Path(data_path)
        df = pd.read_csv(p)
        if columns:
            cols = [columns] if isinstance(columns, str) else list(columns)
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"columns not found in {p.name}: {missing}")
            df = df[cols]
        num = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num:
            raise ValueError("no numeric columns found")
        return df, num

    def outlier_report(self, data_path: str, columns=None, iqr_k: float = 1.5,
                       z_thresh: float = 3.0, alpha: float = 0.05) -> dict:
        df, num = self._load(data_path, columns)
        rows = []
        for c in num:
            s = pd.to_numeric(df[c], errors="coerce").dropna().astype(float)
            n = len(s)
            row = {"column": c, "n": n, "n_missing": int(df[c].isna().sum())}
            if n < 3 or s.std(ddof=1) == 0:
                rows.append({**row, "status": "insufficient_or_constant"})
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
            z = (s - s.mean()) / s.std(ddof=1)
            w, p_w = stats.shapiro(s) if n <= 5000 else (np.nan, np.nan)
            g = float(np.abs(z).max())
            t2 = (n - 2) * g * g / max((n - 1) ** 2 - n * g * g, 1e-12)
            p_g = float(2 * stats.t.sf(np.sqrt(max(t2, 0)), n - 2))
            rows.append({
                "column": c, "n": n, "n_missing": int(df[c].isna().sum()),
                "mean": float(s.mean()), "std": float(s.std(ddof=1)),
                "q1": q1, "q3": q3, "iqr": iqr,
                "fence_low": lo, "fence_high": hi,
                "n_iqr_low": int((s < lo).sum()), "n_iqr_high": int((s > hi).sum()),
                "n_iqr": int(((s < lo) | (s > hi)).sum()),
                "pct_iqr": round(100 * ((s < lo) | (s > hi)).mean(), 3),
                "n_z": int((np.abs(z) > z_thresh).sum()),
                "pct_z": round(100 * (np.abs(z) > z_thresh).mean(), 3),
                "shapiro_W": float(w), "shapiro_p": float(p_w),
                "normal_at_alpha": bool(p_w >= alpha),
                "grubbs_G": g, "grubbs_p": p_g,
                "n_grubbs": int(p_g < alpha),
                "status": "ok",
            })
        return {"report": rows, "n_rows": len(df), "columns": num,
                "frame": df[num], "params": {"iqr_k": iqr_k, "z_thresh": z_thresh,
                                             "alpha": alpha}}

    def standardize(self, data_path: str, column: str,
                    methods=("minmax", "zscore")) -> dict:
        df, num = self._load(data_path, [column])
        if column not in num:
            raise ValueError(f"column '{column}' must be numeric")
        s = pd.to_numeric(df[column], errors="coerce")
        out = df.copy()
        methods = [m.strip() for m in methods] if not isinstance(methods, str) \
            else [m.strip() for m in methods.split(",") if m.strip()]
        rows = []
        for m in methods:
            if m == "minmax":
                v = (s - s.min()) / (s.max() - s.min())
            elif m in ("zscore", "z"):
                v = (s - s.mean()) / s.std(ddof=0)
            else:
                raise ValueError(f"unknown method '{m}', use minmax or zscore")
            name = f"{column}_{m}"
            out[name] = v
            rows.append({"method": m, "column": name, "n": int(v.notna().sum()),
                         "min": float(v.min()), "max": float(v.max()),
                         "mean": float(v.mean()), "std": float(v.std(ddof=0))})
        rows.insert(0, {"method": "raw", "column": column, "n": int(s.notna().sum()),
                        "min": float(s.min()), "max": float(s.max()),
                        "mean": float(s.mean()), "std": float(s.std(ddof=0))})
        return {"frame": out, "summary": rows, "column": column,
                "methods": [r["method"] for r in rows[1:]]}

    def discretize(self, data_path: str, column: str, strategy: str = "equal_freq",
                   n_bins: int = 5, edges=None) -> dict:
        if strategy not in ("equal_width", "equal_freq", "custom"):
            raise ValueError("strategy must be equal_width, equal_freq or custom")
        df, num = self._load(data_path, [column])
        if column not in num:
            raise ValueError(f"column '{column}' must be numeric")
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        if strategy == "custom":
            if not edges or len(edges) < 2:
                raise ValueError("custom strategy requires edges with >= 2 values")
            e = [float(x) for x in edges]
        elif strategy == "equal_width":
            e = np.linspace(s.min(), s.max(), n_bins + 1).tolist()
        else:
            e = [-np.inf] + s.quantile(np.linspace(0, 1, n_bins + 1)[1:-1]).tolist() + [np.inf]
        e = sorted(set(e))
        labels = [f"B{i+1}" for i in range(len(e) - 1)]
        cat = pd.cut(s, bins=e, labels=labels, include_lowest=True)
        cnt = cat.value_counts().sort_index()
        rows = []
        for i, lab in enumerate(labels):
            lo = "-inf" if e[i] == -np.inf else round(e[i], 4)
            hi = "inf" if e[i + 1] == np.inf else round(e[i + 1], 4)
            rows.append({"bin": lab, "lower": lo, "upper": hi,
                         "count": int(cnt.get(lab, 0)),
                         "pct": round(100 * cnt.get(lab, 0) / len(s), 2)})
        out = df.copy()
        out[f"{column}_bin"] = cat.astype(object)
        return {"frame": out, "counts": rows, "column": column,
                "strategy": strategy, "edges": [float(x) if np.isfinite(x) else str(x) for x in e]}
