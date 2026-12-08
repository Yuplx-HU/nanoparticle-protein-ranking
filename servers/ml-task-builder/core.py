"""ml-task-builder — split a cleaned feature table into per-target training tasks.

Consumes a feature dir conforming to the `ml_features` contract:
    features.csv  (wide table: samples x features + target columns)
The builder receives its target specification through its own `targets` input,
staying decoupled from its producer.
Produces one task_dir per target conforming to the `ml_training_task` contract
that `traditional-ml-trainer` consumes.

The builder does NOT impute or engineer features — the upstream producer
(`feature-generation` / `data-quality` / hand-built) must deliver a clean,
complete wide table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from utils.data import read_table

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 1412


def load_feature_csv(feature_dir):
    """Read features.csv from a feature dir (ml_features contract).

    Returns a DataFrame. The builder receives its target specification via its
    own ``targets`` input.
    """
    feature_dir = Path(feature_dir)
    features_csv = feature_dir / "features.csv"
    if not features_csv.exists():
        raise FileNotFoundError(f"features.csv not found in {feature_dir}")
    return read_table(features_csv)


def _parse_targets(targets):
    """Normalise the ``targets`` input into a list of target specs.

    Accepts either a JSON string (``[{"name","column","type","stratify"}]``) or
    a plain comma-separated string of column names (default type 'regression',
    name == column). Returns a list of dicts with keys name/column/type/stratify,
    or None when no targets were supplied.
    """
    if targets is None:
        return None
    if isinstance(targets, str):
        s = targets.strip()
        if not s:
            return None
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            obj = [{"name": c, "column": c, "type": "regression"}
                   for c in [x.strip() for x in s.split(",") if x.strip()]]
    else:
        obj = targets
    if not isinstance(obj, list):
        raise ValueError("targets must be a JSON array or comma-separated names")
    out = []
    for t in obj:
        if isinstance(t, str):
            t = {"name": t, "column": t, "type": "regression"}
        if "column" not in t:
            raise ValueError(f"target spec missing 'column': {t}")
        if "type" not in t:
            raise ValueError(f"target spec missing 'type': {t}")
        ttype = t["type"]
        out.append({
            "name": t.get("name") or t["column"],
            "column": t["column"],
            "type": ttype,
            "stratify": t.get("stratify", ttype == "classification"),
        })
    return out


_IDENTIFIER_COLS = ("uniprot_id", "SMILES", "uid", "smiles", "uniprot")


def _infer_features(df: pd.DataFrame, target_cols: list[str]):
    """Infer numeric/categorical feature columns (excluding identifier and
    target columns). Identifiers are excluded so they are never trained on.
    """
    exclude = set(_IDENTIFIER_COLS) | set(target_cols)
    numeric, categorical = [], []
    for c in df.columns:
        if c in exclude:
            continue
        dt = df[c].dtype
        if dt == object or dt == "category" or dt == bool:
            categorical.append(c)
        else:
            numeric.append(c)
    return numeric, categorical


def _split_indices(n: int, task_type: str, test_size: float, random_state: int, y):
    """Return (train_idx, test_idx). Stratified for classification when y given."""
    from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit

    if task_type == "classification" and y is not None:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(np.zeros(n), y))
    return train_idx, test_idx


def _write_task(task_dir, task_group, name, ttype, col, numeric, categorical,
                X_train, X_test, y_train, y_test):
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "task_group": task_group,
        "task_name": name,
        "task_type": ttype,
        "target_col": col,
        "numeric_feature_names": numeric,
        "categorical_feature_names": categorical,
        "data_status": "imputed+feature_engineered+split",
    }
    with open(task_dir / "task.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    X_train.to_csv(task_dir / "X_train.csv", index=False)
    X_test.to_csv(task_dir / "X_test.csv", index=False)
    y_train.to_frame(name=col).to_csv(task_dir / "y_train.csv", index=False)
    y_test.to_frame(name=col).to_csv(task_dir / "y_test.csv", index=False)


def build_tasks(feature_dir, output_root, targets, test_size=None, random_state=None,
                include_features=None, task_group=None):
    """Split a feature table into one task_dir per target.

    Args:
        feature_dir: dir with features.csv (ml_features contract).
        output_root: dir to write task_dirs into (ml_training_task contract).
        targets: target spec — JSON string or list of
            ``{"name", "column", "type", "stratify"}`` dicts (type is
            'regression' | 'classification').             This is the builder's OWN input.
        test_size: split ratio (default 0.2).
        random_state: split seed (default 1412).
        include_features: list[str] | comma-string | None — restrict which
            feature columns to keep (None / empty = all numeric+categorical).
            Enables SHAP-driven reduced-feature retraining.
        task_group: str | None — grouping label used in the output task dir
            name `<task_group>__<target_name>`. Defaults to 'ml_tasks'. This
            skill owns the label; it is NOT read from any upstream context.

    Returns a summary dict: built[], n_built, feature_dir, output_root, task_group.
    """
    df = load_feature_csv(feature_dir)
    # task_group is owned by this skill (output naming); it is NOT read from the
    # upstream context, so the builder stays decoupled from its producer.
    task_group = task_group or "ml_tasks"
    targets = _parse_targets(targets)
    if not targets:
        raise ValueError(
            "targets must be provided")

    test_size = float(test_size) if test_size is not None else DEFAULT_TEST_SIZE
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    random_state = int(random_state) if random_state is not None else DEFAULT_RANDOM_STATE

    target_cols = [t["column"] for t in targets]
    numeric, categorical = _infer_features(df, target_cols)

    feature_cols = numeric + categorical
    if include_features:
        if isinstance(include_features, str):
            include_features = [s.strip() for s in include_features.split(",") if s.strip()]
        unknown = [c for c in include_features if c not in feature_cols]
        if unknown:
            raise ValueError(f"include_features not present in feature set: {unknown}")
        feature_cols = [c for c in feature_cols if c in set(include_features)]
    numeric = [c for c in numeric if c in set(feature_cols)]
    categorical = [c for c in categorical if c in set(feature_cols)]
    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Feature columns not found in features.csv: {missing_feats}")
    missing_targets = [t["column"] for t in targets if t["column"] not in df.columns]
    if missing_targets:
        raise ValueError(f"Target columns not found in features.csv: {missing_targets}")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    built = []
    for t in targets:
        name = t["name"]
        col = t["column"]
        ttype = t["type"]
        if ttype not in ("regression", "classification"):
            raise ValueError(f"target '{name}' type must be 'regression'|'classification', got {ttype!r}")
        stratify = bool(t.get("stratify", ttype == "classification"))
        X = df[feature_cols]
        y = df[col]
        y_for_split = y if stratify else None
        train_idx, test_idx = _split_indices(len(df), ttype, test_size, random_state, y_for_split)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        task_dir = output_root / f"{task_group}__{name}"
        _write_task(task_dir, task_group, name, ttype, col, numeric, categorical,
                    X_train, X_test, y_train, y_test)
        built.append(str(task_dir))

    return {
        "built": built,
        "n_built": len(built),
        "feature_dir": str(feature_dir),
        "output_root": str(output_root),
        "task_group": task_group,
    }


def list_built_tasks(output_root):
    """List every task_dir under output_root that has a task.json."""
    output_root = Path(output_root)
    if not output_root.exists():
        return []
    out = []
    for d in sorted(output_root.iterdir()):
        tj = d / "task.json"
        if d.is_dir() and tj.exists():
            with open(tj, "r", encoding="utf-8") as f:
                meta = json.load(f)
            out.append({
                "task_dir": str(d),
                "task_name": meta.get("task_name"),
                "task_type": meta.get("task_type"),
                "target_col": meta.get("target_col"),
                "n_numeric": len(meta.get("numeric_feature_names") or []),
                "n_categorical": len(meta.get("categorical_feature_names") or []),
            })
    return out
