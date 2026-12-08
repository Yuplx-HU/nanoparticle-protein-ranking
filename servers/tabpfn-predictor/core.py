"""PC-bond TabPFN predictor — end-to-end core.

The served model is the TabPFN fitted on the PC-bond training set (c16 /
pair_key_strict / set_3, the 264-row outer_train). This module reproduces the
entire frozen inference pipeline; the caller only supplies raw pair rows:

    raw pairs (00_raw/pairs.csv schema)
      -> feature generation (protein from sequence, molecule from SMILES)
      -> pair features: protein differences, concentration log10 difference,
         molecule passthrough, context columns
      -> FoldTransform fitted on outer_train (no imputation; NaN kept)
      -> frozen 16 columns -> CSV roundtrip (matches training read path)
      -> fitted TabPFN predict_proba

No workspace, gateway, or refit is needed. ``model/`` holds the fitted artifacts and cached sequences.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))          # fold_transform.FoldTransform for joblib

TIE_DECIMALS = 12
CONTEXT_COLS = ["paper_doi", "sid", "unit_index_a", "unit_index_b", "protein_a", "protein_b"]

_META: dict | None = None
_EST = None
_FT = None
_PROTMOD = None
_MOLMOD = None
_SEQS: dict[str, str] | None = None


# ── artifacts ───────────────────────────────────────────────────────────────
def load_meta() -> dict:
    global _META
    if _META is None:
        _META = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
    return _META


def _artifacts():
    """Load the fitted model/transform and the training-time feature generators."""
    global _EST, _FT, _PROTMOD, _MOLMOD, _SEQS
    if _EST is None:
        import joblib
        _EST = joblib.load(MODEL_DIR / "tabpfn.joblib")
        _FT = joblib.load(MODEL_DIR / "fold_transform.joblib")
        import protein_feature_generator as protmod
        import molecular_feature_generator as molmod
        _PROTMOD, _MOLMOD = protmod, molmod
        # Sequences are fetched from UniProt by the training-time generator;
        # the cached ones ship with the model so a repeat call stays offline.
        seq = pd.read_csv(MODEL_DIR / "protein_sequences.csv", encoding="utf-8-sig")
        _SEQS = dict(zip(seq.uniprot_id.astype(str), seq.sequence.astype(str)))
    return _EST, _FT, _PROTMOD, _MOLMOD, _SEQS


def model_info() -> dict:
    """Provenance of the served model (source, training rows, features, md5)."""
    m = load_meta()
    return {k: m[k] for k in ("model", "task", "source_dataset", "source_md5", "cond",
                              "split", "set", "n_outer_train", "n_pos", "features",
                              "imputation", "standardization", "md5")}


# ── I/O ─────────────────────────────────────────────────────────────────────
def _read(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    return pd.read_csv(p, encoding="utf-8-sig", low_memory=False)


# ── feature engineering (frozen: mirrors 03_expanded/expand_integrate.py) ──
def _protein_descriptors(ids: list[str]) -> pd.DataFrame:
    """Call the training-time protein generator on each UniProt id."""
    _, _, protmod, _, seqs = _artifacts()
    rows = {}
    for uid in ids:
        if uid in rows:
            continue
        seq = seqs.get(uid)
        if seq is None:
            got = protmod.get_protein_sequence(uid)
            seq = got.get("sequence") if isinstance(got, dict) else None
        if not seq:
            raise ValueError(f"cannot fetch sequence for protein id {uid!r}")
        rows[uid] = protmod.get_protein_physicochemical_features(seq, None, None)
    return pd.DataFrame.from_dict(rows, orient="index")


def _molecule_descriptors(smiles: list[str]) -> pd.DataFrame:
    """Call the training-time molecule generator on each coating SMILES."""
    _, _, _, molmod, _ = _artifacts()
    rows = {}
    for smi in smiles:
        if smi in rows:
            continue
        rows[smi] = molmod.get_molecular_features(smi, None, None, False, 1412)
    return pd.DataFrame.from_dict(rows, orient="index")


def build_pair_features(pairs: pd.DataFrame) -> pd.DataFrame:
    """Raw pair table -> the pair-feature table used in training."""
    m = load_meta()
    missing = [c for c in ("first_chain_a", "first_chain_b", "surface_smiles",
                           "protein_conc_mol_l_a", "protein_conc_mol_l_b")
               if c not in pairs.columns]
    if missing:
        raise ValueError(f"raw pair table is missing columns: {missing}")

    ids_a = pairs.first_chain_a.astype(str).tolist()
    ids_b = pairs.first_chain_b.astype(str).tolist()
    smis = pairs.surface_smiles.astype(str).tolist()
    pd_all = _protein_descriptors(ids_a + ids_b)
    md_all = _molecule_descriptors(smis)
    a = pd_all.reindex(ids_a).reset_index(drop=True)
    b = pd_all.reindex(ids_b).reset_index(drop=True)
    ma = md_all.reindex(smis).reset_index(drop=True)

    blocks: dict[str, np.ndarray] = {}
    for c in m["protein_keep"]:
        blocks["d_" + c] = a[c].to_numpy(float) - b[c].to_numpy(float)

    conc_a = pd.to_numeric(pairs.protein_conc_mol_l_a, errors="coerce").to_numpy(float)
    conc_b = pd.to_numeric(pairs.protein_conc_mol_l_b, errors="coerce").to_numpy(float)
    if np.any(conc_a[~np.isnan(conc_a)] <= 0) or np.any(conc_b[~np.isnan(conc_b)] <= 0):
        raise ValueError("protein concentrations must be > 0 for log10 difference")
    blocks["protein_conc_mol_l_a_log10"] = np.log10(conc_a)
    blocks["protein_conc_mol_l_b_log10"] = np.log10(conc_b)
    blocks["d_protein_conc_log10"] = (blocks["protein_conc_mol_l_a_log10"]
                                      - blocks["protein_conc_mol_l_b_log10"])
    blocks["protein_conc_mol_l_a"] = conc_a
    blocks["protein_conc_mol_l_b"] = conc_b

    for c in m["molecule_keep"]:
        blocks["m_" + c] = ma[c].to_numpy(float)

    derived = set(blocks)
    for c in m["kept_columns"]:
        if c in derived or c.startswith(("d_", "m_")) or c in CONTEXT_COLS or c == "y":
            continue
        if c in pairs.columns:
            blocks[c] = pairs[c].to_numpy()

    base = pairs[[c for c in CONTEXT_COLS if c in pairs.columns]].copy()
    if "y" in pairs.columns:
        base["y"] = pairs.y.to_numpy()
    base["group"] = pairs.paper_doi.astype(str) + "|" + pairs.sid.astype(str)
    out = pd.concat([base, pd.DataFrame(blocks, index=pairs.index)], axis=1)
    order = CONTEXT_COLS + ["group"] + m["kept_columns"] + (["y"] if "y" in out.columns else [])
    return out[[c for c in order if c in out.columns]]


def _csv_roundtrip(df: pd.DataFrame) -> pd.DataFrame:
    """Training matrices were written to CSV then read back; reproduce that exactly."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    return pd.read_csv(io.StringIO(buf.getvalue()), encoding="utf-8-sig")


def matrix(pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Raw pairs -> (X of frozen features, y if present)."""
    m = load_meta()
    _, ft, _, _, _ = _artifacts()
    pf = build_pair_features(pairs)
    cols = CONTEXT_COLS + ["group"] + m["kept_columns"] + (["y"] if "y" in pf.columns else [])
    t = _csv_roundtrip(ft.transform(pf[[c for c in cols if c in pf.columns]]))
    X = t[m["features"]].to_numpy(float)
    y = t["y"].to_numpy(int) if "y" in t.columns else None
    return X, y


def mirror_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Swap the two sides of every ordered pair (a<->b, d_* negated, y flipped)."""
    out = pairs.copy()
    groups: dict[tuple[str, str], list[str]] = {}
    pat = re.compile(r"^(.*)_([ab])(_log10)?$")
    for c in pairs.columns:
        mt = pat.match(c)
        if mt:
            groups.setdefault((mt.group(1), mt.group(3) or ""), []).append(c)
    for ca, cb in groups.values():
        if "a" in ca and "b" in cb:
            out[ca], out[cb] = pairs[cb].to_numpy(), pairs[ca].to_numpy()
    for c in pairs.columns:
        if c.startswith("d_"):
            out[c] = -pairs[c].to_numpy()
    if "y" in pairs.columns:
        out["y"] = 1 - pairs["y"].to_numpy()
    return out


# ── prediction ──────────────────────────────────────────────────────────────
def predict_pairs(input_csv: str, mirror_csv: str = "", truth_csv: str = "",
                  out_csv: str = "", batch_cols: str = "paper_doi,sid",
                  limit: int = 10) -> dict:
    """Score raw pair rows with the trained TabPFN model.

    input_csv : raw pair table (00_raw/pairs.csv schema), one row per ordered pair.
    mirror_csv : optional a/b-swapped raw table; derived automatically if omitted.
    truth_csv : optional (paper_doi, unit_index, logKb) for ranking metrics.
    out_csv : optional path for the scored table.
    """
    m = load_meta()
    est, _, _, _, _ = _artifacts()
    df = _read(input_csv)
    if df.empty:
        raise ValueError("input table is empty")

    X, y = matrix(df)
    p = np.asarray(est.predict_proba(X)[:, 1], dtype=float)

    out = df.copy()
    out["p"] = p
    res: dict = {
        "model": {"cond": m["cond"], "split": m["split"], "set": m["set"],
                  "n_outer_train": m["n_outer_train"], "n_features": len(m["features"]),
                  "source": m["source_dataset"]},
        "n_rows": int(len(out)),
        "features": m["features"],
    }
    if y is not None:
        from sklearn.metrics import roc_auc_score
        res["classification"] = {
            "n": int(len(y)), "acc": float(((p > 0.5).astype(int) == y).mean()),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None}

    mir = _read(mirror_csv) if mirror_csv else mirror_pairs(df)
    if len(mir) != len(out):
        raise ValueError(f"mirror has {len(mir)} rows, input has {len(out)}")
    Xm, _ = matrix(mir)
    out["p_mirror"] = np.asarray(est.predict_proba(Xm)[:, 1], dtype=float)

    batch = [c.strip() for c in batch_cols.split(",") if c.strip()]
    if all(c in out.columns for c in batch) and {"unit_index_a", "unit_index_b"}.issubset(out.columns):
        truth = _load_truth(truth_csv) if truth_csv else None
        out["s"], out["rank"] = np.nan, np.nan
        recs = []
        for key, g in out.groupby(batch, sort=False):
            ids = sorted(set(g.unit_index_a) | set(g.unit_index_b))
            if len(ids) < 2:
                continue
            tot = {i: 0.0 for i in ids}
            for _, r in g.iterrows():
                d = float(r["p"]) - float(r["p_mirror"])
                tot[r.unit_index_a] += d
                tot[r.unit_index_b] -= d
            s = {i: tot[i] / (len(ids) - 1) for i in ids}
            out.loc[g.index, "s"] = g.unit_index_a.map(s).to_numpy()
            order = sorted(ids, key=lambda i: -round(s[i], TIE_DECIMALS))
            rk = {i: k + 1 for k, i in enumerate(order)}
            out.loc[g.index, "rank"] = g.unit_index_a.map(rk).to_numpy()
            rec = {c: (key if not isinstance(key, tuple) else key[batch.index(c)]) for c in batch}
            rec["n"] = len(ids)
            if truth is not None:
                doi = (key if not isinstance(key, tuple) else key[batch.index("paper_doi")]) \
                    if "paper_doi" in batch else None
                per = {i: truth[(doi, i)] for i in ids if (doi, i) in truth}
                if len(per) == len(ids):
                    rec.update(_batch_metrics(s, per))
            recs.append(rec)
        if recs:
            R = pd.DataFrame(recs)
            summary = {"n_batches": int(len(R))}
            for c in ["top1", "down1", "kendall_b", "spearman_rho"]:
                if c in R.columns:
                    summary[c] = float(R[c].mean())
            res["ranking"] = summary
            out = out.merge(R.drop(columns=["n"]), on=batch, how="left")

    res["preview"] = out.head(max(1, int(limit))).to_dict(orient="records")
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False, encoding="utf-8-sig")
        res["pred_csv"] = str(out_csv)
    return res


def _load_truth(path: str) -> dict:
    d = _read(path)
    for c in ("paper_doi", "unit_index", "logKb"):
        if c not in d.columns:
            raise ValueError(f"truth_csv must contain 'paper_doi', 'unit_index', 'logKb' (missing {c})")
    return {(str(p), int(i)): float(v) for p, i, v in zip(d.paper_doi, d.unit_index, d.logKb)}


# ── ranking metrics ────────────────────────────────────────────────────────
def _ranks(v: np.ndarray) -> np.ndarray:
    return pd.Series(-v).rank(method="average").to_numpy()


def _tau_b(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return np.nan
    c = d = tx = ty = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0:
                tx += 1
            if dy == 0:
                ty += 1
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                c += 1
            else:
                d += 1
    n0 = n * (n - 1) / 2
    den = np.sqrt((n0 - tx) * (n0 - ty))
    return float((c - d) / den) if den > 0 else np.nan


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else np.nan


def _batch_metrics(score: dict, truth: dict) -> dict:
    ids = sorted(truth)
    s = np.round(np.array([score[i] for i in ids], float), TIE_DECIMALS)
    v = np.array([truth[i] for i in ids], float)
    order = np.argsort(-s, kind="stable")
    tau, rho = _tau_b(s, v), _spearman(s, v)
    return {"top1": float(order[0] == int(np.argmax(v))),
            "down1": float(order[-1] == int(np.argmin(v))),
            "kendall_b": 0.0 if np.isnan(tau) else tau,
            "spearman_rho": 0.0 if np.isnan(rho) else rho}
