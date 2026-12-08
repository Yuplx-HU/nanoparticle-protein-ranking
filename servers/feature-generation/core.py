"""Feature-generation core: compute computable features from identifiers.

Local module for ``servers/feature-generation/server.py``. Holds ALL business
logic — ``server.py`` only wraps it.

Pipeline (per the bioai-lab pipeline: filter -> FEATURES -> impute -> split -> train):
  1. Read a raw table that contains a protein-id column (UniProt) and a
     molecule column (SMILES), plus optional target / pass-through columns.
  2. Fetch protein sequences (cached, network) and compute scalar physicochemical
     features; compute molecule descriptors from SMILES.
  3. Merge into one wide table and write it as ``features.csv`` — the ml_features
     deliverable. The CSV header and column dtypes are self-describing, and
     downstream stages (e.g. imputation) consume the table directly.

No heavy third-party import at module top: RDKit / biopython / gor4 / ESM are
loaded lazily inside the functions that need them (and under unique
``sys.modules`` names, avoiding gateway import collisions).
"""
import importlib.util as _ilu
import json
from pathlib import Path

import pandas as pd

from utils.data import read_table


_GEN_CACHE = {}


def _load_gen(mod_name: str):
    """Load a local generator module under a unique sys.modules name."""
    if mod_name not in _GEN_CACHE:
        sd = Path(__file__).resolve().parent
        spec = _ilu.spec_from_file_location(
            f"{mod_name}_{sd.name.replace('-', '_')}", str(sd / f"{mod_name}.py"))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GEN_CACHE[mod_name] = mod
    return _GEN_CACHE[mod_name]


def list_feature_names():
    """Static feature-name lists (no heavy imports beyond what names need)."""
    prot = _load_gen('protein_feature_generator').get_all_protein_feature_names()
    mol_mod = _load_gen('molecular_feature_generator')
    mol_2d = [n for n in mol_mod.get_all_molecule_feature_names()
              if n not in mol_mod.get_all_molecule_3d_feature_names()]
    mol_3d = mol_mod.get_all_molecule_3d_feature_names()
    return {"protein_feature_names": prot, "molecule_2d_feature_names": mol_2d,
            "molecule_3d_feature_names": mol_3d}


class FeatureGenerator:
    def __init__(self, cache_dir: str = None, use_feature_cache: bool = True):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.use_feature_cache = use_feature_cache

    # ----- sequence fetch (network + cache) -----
    def _sequence_cache_path(self, cache_dir: Path):
        return cache_dir / "protein_sequences.csv"

    def fetch_sequences(self, uniprot_ids, timeout: int = 30, cache_dir: str = None):
        """Fetch sequences for the given UniProt IDs. Returns {id: sequence}.

        Caches successful fetches in ``<cache_dir>/protein_sequences.csv`` so
        reruns avoid re-hitting UniProt. IDs already cached are not re-fetched.
        IDs that cannot be resolved are absent from the returned dict.
        """
        cache_dir = Path(cache_dir) if cache_dir else (self.cache_dir or Path("."))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._sequence_cache_path(cache_dir)

        cached = {}
        if cache_path.exists():
            try:
                cdf = pd.read_csv(cache_path)
                if {"uniprot_id", "sequence"}.issubset(cdf.columns):
                    cached = dict(zip(cdf["uniprot_id"].astype(str), cdf["sequence"].astype(str)))
            except Exception:
                cached = {}

        prot_mod = _load_gen('protein_feature_generator')
        result = {}
        to_fetch = [uid for uid in uniprot_ids if str(uid) not in cached]
        for uid in uniprot_ids:
            sid = str(uid)
            if sid in cached:
                result[sid] = cached[sid]
        for uid in to_fetch:
            sid = str(uid)
            try:
                rec = prot_mod.get_protein_sequence(sid, timeout=timeout)
                seq = rec.get("sequence")
                if seq:
                    result[sid] = seq
                    cached[sid] = seq
            except Exception:
                continue

        if to_fetch:
            pd.DataFrame(
                [{"uniprot_id": k, "sequence": v} for k, v in cached.items()]
            ).to_csv(cache_path, index=False)

        return result

    # ----- computed-feature cache (keyed by id, fingerprinted by params) -----
    def _feature_cache_dir(self, cache_dir: Path) -> Path:
        return Path(cache_dir) / "_feature_cache"

    def _read_feature_cache(self, cache_dir, name: str, fingerprint: str, key_col: str) -> dict:
        d = self._feature_cache_dir(cache_dir)
        csv_path = d / f"{name}_features.csv"
        meta_path = d / f"{name}_features.meta.json"
        if not (csv_path.exists() and meta_path.exists()):
            return {}
        try:
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            if m.get("fingerprint") != fingerprint:
                return {}  # params changed -> invalidate
            cdf = pd.read_csv(csv_path)
            if key_col not in cdf.columns:
                return {}
            return {str(r[key_col]): r.drop(key_col).to_dict() for _, r in cdf.iterrows()}
        except Exception:
            return {}

    def _write_feature_cache(self, cache_dir, name: str, fingerprint: str, key_col: str, rows: dict) -> None:
        if not rows:
            return
        d = self._feature_cache_dir(cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = key_col
        df = df.reset_index()
        df.to_csv(d / f"{name}_features.csv", index=False)
        (d / f"{name}_features.meta.json").write_text(
            json.dumps({"fingerprint": fingerprint}), encoding="utf-8")

    # ----- main entry -----
    def generate(self, input_csv: str, out_dir: str,
                 uniprot_col: str = "uniprot_id", smiles_col: str = "SMILES",
                 protein_features: bool = True, molecule_features: bool = True,
                 use_3d: bool = False, include_features=None, exclude_features=None,
                 random_state: int = 1412,
                 cache_dir: str = None, drop_missing: bool = True,
                 sequence_timeout: int = 30, use_feature_cache: bool = True,
                 add_embeddings: bool = False, embedding_model: str = "esm2_t6_8M_UR50D",
                 embedding_level: str = "sequence", embedding_device: str = "cpu"):
        """Compute features and write the ml_features-shaped output.

        Returns a summary dict (n_samples, feature columns, meta path, ...).
        Raises ValueError on bad input; RuntimeError if nothing could be computed.
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cache_dir = cache_dir or self.cache_dir or str(out_path / "_sequence_cache")

        include_features = include_features or []
        exclude_features = exclude_features or []

        df = read_table(input_csv)
        if df.empty:
            raise ValueError(f"Input table is empty: {input_csv}")

        computed_cols = []
        esm_feature_cols = []  # column names produced by the ESM embedding block
        missing_protein, missing_mol = [], []

        # --- protein features ---
        if protein_features and uniprot_col in df.columns:
            ids = [str(x) for x in df[uniprot_col].dropna().unique().tolist()]
            seq_map = self.fetch_sequences(ids, timeout=sequence_timeout, cache_dir=cache_dir)
            prot_mod = _load_gen('protein_feature_generator')
            fp = json.dumps({"include": sorted(include_features or []),
                             "exclude": sorted(exclude_features or [])})
            prot_cache = self._read_feature_cache(
                cache_dir, "protein", fp, uniprot_col) if use_feature_cache else {}
            rows = {}
            for uid in ids:
                seq = seq_map.get(uid)
                if not seq:
                    missing_protein.append(uid)
                    continue
                if uid in prot_cache:
                    rows[uid] = prot_cache[uid]
                    continue
                try:
                    feats = prot_mod.get_protein_physicochemical_features(
                        seq, include_features or None, exclude_features or None)
                    prot_cache[uid] = feats
                    rows[uid] = feats
                except Exception:
                    missing_protein.append(uid)
            if use_feature_cache and prot_cache:
                self._write_feature_cache(cache_dir, "protein", fp, uniprot_col, prot_cache)
            if rows:
                prot_df = pd.DataFrame.from_dict(rows, orient="index")
                prot_df.index.name = uniprot_col
                df = df.merge(prot_df, left_on=uniprot_col, right_index=True, how="left")
                computed_cols += list(prot_df.columns)

        # --- molecule features ---
        if molecule_features and smiles_col in df.columns:
            smis = [str(x) for x in df[smiles_col].dropna().unique().tolist()]
            mol_mod = _load_gen('molecular_feature_generator')
            fp = json.dumps({"include": sorted(include_features or []),
                             "exclude": sorted(exclude_features or []),
                             "use_3d": bool(use_3d)})
            mol_cache = self._read_feature_cache(
                cache_dir, "molecule", fp, smiles_col) if use_feature_cache else {}
            rows = {}
            for smi in smis:
                if smi in mol_cache:
                    rows[smi] = mol_cache[smi]
                    continue
                try:
                    feats = mol_mod.get_molecular_features(
                        smi, include_features or None, exclude_features or None, use_3d, random_state)
                    mol_cache[smi] = feats
                    rows[smi] = feats
                except Exception:
                    missing_mol.append(smi)
            if use_feature_cache and mol_cache:
                self._write_feature_cache(cache_dir, "molecule", fp, smiles_col, mol_cache)
            if rows:
                mol_df = pd.DataFrame.from_dict(rows, orient="index")
                mol_df.index.name = smiles_col
                df = df.merge(mol_df, left_on=smiles_col, right_index=True, how="left")
                computed_cols += list(mol_df.columns)

        # --- optional ESM embeddings (high-dimensional) ---
        # Gate only on the identifier column, NOT on protein_features: the
        # embedding block fetches its own sequences, so it must run whenever
        # add_embeddings is set, even when protein scalar features are off.
        if add_embeddings and uniprot_col in df.columns:
            ids = [str(x) for x in df[uniprot_col].dropna().unique().tolist()]
            seq_map = self.fetch_sequences(ids, timeout=sequence_timeout, cache_dir=cache_dir)
            emb_mod = _load_gen('protein_embedding')
            data = [(uid, seq_map[uid]) for uid in ids if seq_map.get(uid)]
            embs = emb_mod.get_protein_embedding_features(
                data, model_name=embedding_model, level=embedding_level, device=embedding_device)
            if embs:
                dim = len(embs[0][1]) if embedding_level == "sequence" else embs[0][1].shape[1]
                emb_rows = {label: emb.flatten().tolist() if hasattr(emb, "flatten") else emb.tolist()
                            for label, emb in embs}
                emb_df = pd.DataFrame.from_dict(emb_rows, orient="index")
                emb_df.columns = [f"prot_emb_{i}" for i in range(emb_df.shape[1])]
                emb_df.index.name = uniprot_col
                df = df.merge(emb_df, left_on=uniprot_col, right_index=True, how="left")
                emb_cols = list(emb_df.columns)
                computed_cols += emb_cols
                esm_feature_cols += emb_cols

        if not computed_cols:
            raise RuntimeError(
                "No features computed. Check that uniprot_col/smiles_col exist and "
                "identifiers resolve (missing proteins: %d, molecules: %d)."
                % (len(set(missing_protein)), len(set(missing_mol))))

        # drop rows that lost an identifier we could not process
        if drop_missing:
            if missing_protein and uniprot_col in df.columns:
                df = df[~df[uniprot_col].astype(str).isin(set(missing_protein))]
            if missing_mol and smiles_col in df.columns:
                df = df[~df[smiles_col].astype(str).isin(set(missing_mol))]

        # Identifier columns are never treated as features.
        excluded = {uniprot_col, smiles_col}
        # Honor exclude_features: drop those raw columns from the feature table.
        # They are typically leakage-prone OUTCOME columns (e.g. delta G is the
        # thermodynamic twin of log Ka), not model inputs. Never drop an
        # identifier column even if it is listed.
        if exclude_features:
            drop_cols = [c for c in exclude_features
                         if c in df.columns and c not in excluded]
            if drop_cols:
                df = df.drop(columns=drop_cols)
        computed_set = set(computed_cols)
        numeric_feats = list(computed_cols) + [
            c for c in df.columns
            if c not in excluded and c not in computed_set and pd.api.types.is_numeric_dtype(df[c])]
        categorical_feats = [
            c for c in df.columns
            if c not in excluded and c not in computed_set and not pd.api.types.is_numeric_dtype(df[c])]

        # Classify computed columns into the two feature families. ESM
        # embeddings carry the reserved "prot_emb_" prefix; everything else is
        # a physicochemical descriptor (protein scalars + molecule RDKit 2D/3D).
        esm_set = set(esm_feature_cols)
        physicochemical_feature_columns = [c for c in computed_cols if c not in esm_set]
        esm_feature_columns_out = [c for c in computed_cols if c in esm_set]

        features_csv = out_path / "features.csv"
        df.to_csv(features_csv, index=False)

        return {
            "feature_dir": str(out_path),
            "features_csv": str(features_csv),
            "n_samples": int(df.shape[0]),
            "n_features": len(numeric_feats) + len(categorical_feats),
            "n_numeric_features": len(numeric_feats),
            "n_categorical_features": len(categorical_feats),
            "physicochemical_feature_columns": physicochemical_feature_columns,
            "esm_feature_columns": esm_feature_columns_out,
            "data_status": "feature_engineered",
            "dropped_protein_ids": sorted(set(missing_protein)),
            "dropped_molecule_smiles": sorted(set(missing_mol)),
        }


def construct_features(input_csv: str, out_dir: str, spec_path: str,
                       id_columns: str = "", target_columns: str = "",
                       drop_input_cols: bool = False):
    """Engineer new features from columns already in the table, per a spec.

    Construction is deterministic per row (ratios, interactions, transforms,
    one-hot). One-hot levels are derived from the INPUT table at call time, so
    when this runs on a training partition it is leakage-safe for that context
    (an unseen level in a later test partition maps to all-zero dummies if the
    spec sets ``handle_unknown="zero"``). The same spec is replayed in
    feature-engineering Step 7 (on X_train) and Step 9 (per CV fold), keeping the
    transforms reproducible.

    Args:
        input_csv: table to construct from (typically already imputed).
        out_dir: directory to write the constructed table into.
        spec_path: path to a JSON list of operation dicts (see below).
        id_columns: comma-sep columns to pass through untouched (never used as
            construct inputs); typically identifiers.
        target_columns: comma-sep columns excluded from construct inputs (the
            prediction target must never feed feature construction); passed through.
        drop_input_cols: if true, drop the source columns after constructing.

    Spec operations (one dict each):
        {"op": "one_hot", "columns": [...], "drop_first": true, "handle_unknown": "zero"}
        {"op": "ratio", "numerator": "a", "denominator": "b", "name": "a_per_b"}
        {"op": "interaction", "a": "a", "b": "b", "name": "a_x_b"}
        {"op": "log1p", "columns": [...], "suffix": "_log"}
        {"op": "sqrt", "columns": [...], "suffix": "_sqrt"}
        {"op": "polynomial", "columns": [...], "degree": 2,
         "interaction_only": False, "include_bias": False}
        {"op": "gaussian", "a": "col_a", "b": "col_b", "sigma": 1.0,
         "name": "gauss_col_a_col_b"}

    Returns a summary dict (constructed_csv, n_constructed, constructed_columns).
    Raises ValueError on bad spec or unreadable input.
    """
    import json as _json
    import numpy as np
    from sklearn.preprocessing import PolynomialFeatures

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        spec = _json.loads(Path(spec_path).read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"Cannot read construct spec {spec_path}: {e}")
    if not isinstance(spec, list):
        raise ValueError("construct spec must be a JSON list of operation dicts")

    df = read_table(input_csv)
    if df.empty:
        raise ValueError(f"Input table is empty: {input_csv}")

    exclude = set(_split_csv(id_columns)) | set(_split_csv(target_columns))
    constructed = []
    warnings = []

    for i, op in enumerate(spec):
        kind = (op or {}).get("op")
        try:
            if kind == "one_hot":
                for col in op.get("columns", []):
                    if col not in df.columns or col in exclude:
                        warnings.append(f"one_hot: skip missing/excluded '{col}'")
                        continue
                    dummies = pd.get_dummies(
                        df[col], prefix=col,
                        drop_first=bool(op.get("drop_first", True)))
                    df = pd.concat([df, dummies], axis=1)
                    constructed += list(dummies.columns)
            elif kind == "ratio":
                num, den = op.get("numerator"), op.get("denominator")
                name = op.get("name") or f"{num}_per_{den}"
                if num not in df.columns or den not in df.columns:
                    warnings.append(f"ratio: skip missing '{num}'/'{den}'")
                    continue
                den_v = df[den].replace(0, np.nan)
                df[name] = (df[num] / den_v).astype(float)
                constructed.append(name)
            elif kind == "interaction":
                a, b = op.get("a"), op.get("b")
                name = op.get("name") or f"{a}_x_{b}"
                if a not in df.columns or b not in df.columns:
                    warnings.append(f"interaction: skip missing '{a}'/'{b}'")
                    continue
                df[name] = (df[a].astype(float) * df[b].astype(float))
                constructed.append(name)
            elif kind == "log1p":
                for col in op.get("columns", []):
                    if col not in df.columns or col in exclude:
                        warnings.append(f"log1p: skip missing/excluded '{col}'")
                        continue
                    suffix = op.get("suffix", "_log")
                    df[col + suffix] = np.log1p(df[col].astype(float))
                    constructed.append(col + suffix)
            elif kind == "sqrt":
                for col in op.get("columns", []):
                    if col not in df.columns or col in exclude:
                        warnings.append(f"sqrt: skip missing/excluded '{col}'")
                        continue
                    suffix = op.get("suffix", "_sqrt")
                    df[col + suffix] = np.sqrt(df[col].astype(float).clip(lower=0))
                    constructed.append(col + suffix)
            elif kind == "polynomial":
                cols = [c for c in op.get("columns", [])
                        if c in df.columns and c not in exclude]
                if not cols:
                    warnings.append("polynomial: no usable columns")
                    continue
                interaction_only = bool(op.get("interaction_only", True))
                pf = PolynomialFeatures(
                    degree=int(op.get("degree", 2)),
                    interaction_only=interaction_only,
                    include_bias=bool(op.get("include_bias", False)))
                mat = pf.fit_transform(df[cols].astype(float))
                names = list(pf.get_feature_names_out(cols))
                poly_df = pd.DataFrame(mat, columns=names, index=df.index)
                # When interaction_only is True we keep only the pure-interaction
                # terms (no original / squared columns) because the originals are
                # already present in the table. When it is False we keep the full
                # expansion (originals + squares + interactions) and rename any
                # column that collides with an existing one to avoid silently
                # overwriting the source columns (prepend "_poly").
                if interaction_only:
                    poly_df = poly_df.drop(
                        columns=[c for c in cols if c in poly_df.columns],
                        errors="ignore")
                else:
                    rename = {c: f"_poly_{c}" for c in names if c in df.columns}
                    poly_df = poly_df.rename(columns=rename)
                df = pd.concat([df, poly_df], axis=1)
                constructed += list(poly_df.columns)
            elif kind == "gaussian":
                a, b = op.get("a"), op.get("b")
                if a not in df.columns or b not in df.columns:
                    warnings.append(f"gaussian: skip missing '{a}'/'{b}'")
                    continue
                if a in exclude or b in exclude:
                    warnings.append(f"gaussian: skip excluded '{a}'/'{b}'")
                    continue
                name = op.get("name") or f"gauss_{a}_{b}"
                sigma = op.get("sigma")
                va = df[a].astype(float)
                vb = df[b].astype(float)
                if sigma in (None, "", 0):
                    # adaptive bandwidth: pooled std of the pairwise difference,
                    # so the kernel is scale-free across different feature pairs
                    sigma = float(np.nanstd((va - vb).to_numpy()))
                sigma = float(sigma)
                if sigma <= 0:
                    sigma = 1.0
                df[name] = np.exp(-((va - vb) ** 2) / (2.0 * sigma ** 2))
                constructed.append(name)
            else:
                warnings.append(f"op #{i}: unknown op '{kind}'")
        except Exception as e:
            warnings.append(f"op #{i} ({kind}) failed: {e}")

    if drop_input_cols:
        src_cols = []
        for op in spec:
            if op.get("op") == "one_hot":
                src_cols += op.get("columns", [])
        src_cols = [c for c in dict.fromkeys(src_cols) if c in df.columns]
        df = df.drop(columns=src_cols)

    constructed_csv = out_path / "constructed.csv"
    df.to_csv(constructed_csv, index=False)
    return {
        "constructed_csv": str(constructed_csv),
        "n_samples": int(df.shape[0]),
        "n_constructed": len(constructed),
        "constructed_columns": constructed,
        "warnings": warnings,
    }


def _split_csv(v):
    if not v:
        return []
    return [s.strip() for s in str(v).split(",") if s.strip()]
