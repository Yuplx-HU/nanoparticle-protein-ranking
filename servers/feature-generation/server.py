"""feature-generation skill — MCP/HTTP gateway plugin + business logic.

Three exports: build(skill_dir, env) / register(mcp) / http_routes().
Standalone: python server.py [--http --port=8761]

Computes computable features from protein (UniProt ID) and small-molecule
(SMILES) identifiers, writing an ``ml_features``-contract wide table.
Heavy libs (RDKit / biopython / gor4 / ESM) load lazily inside ``core.py``.
"""
import importlib.util as _ilu
from pathlib import Path

from utils.env import env_getter
from utils.params import parse_bool, parse_int
from utils.state import ensure_built


_state = None


def _load_core(skill_dir: Path):
    """Load core.py under a UNIQUE sys.modules name (§3.3)."""
    sd = Path(skill_dir).resolve()
    spec = _ilu.spec_from_file_location(
        f"core_{sd.name.replace('-', '_')}", str(sd / "core.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(skill_dir: Path, env: dict | None = None) -> None:
    global _state
    _env = env_getter(env)
    core_mod = _load_core(skill_dir)
    _state = {
        "env": _env,
        "core_mod": core_mod,
        "generator": core_mod.FeatureGenerator(cache_dir=_env("FEATURE_CACHE_DIR")),
    }


def _check():
    ensure_built(_state, "feature-generation")


def _split_csv(v):
    if not v:
        return None
    return [s.strip() for s in str(v).split(",") if s.strip()]


def _common_generate(input_csv: str, out_dir: str, *,
                     uniprot_col: str = "uniprot_id", smiles_col: str = "SMILES",
                     use_3d: bool = False, include_features: str = "", exclude_features: str = "",
                     random_state: int = 1412, cache_dir: str = "",
                     drop_missing: bool = True, sequence_timeout: int = 30,
                     use_feature_cache: bool = True,
                     add_embeddings: bool = False, embedding_model: str = "esm2_t6_8M_UR50D",
                     embedding_level: str = "sequence", embedding_device: str = "cpu",
                     protein_features: bool = True, molecule_features: bool = True):
    """Shared body for the three single-method endpoints (single source of truth).

    Feature extraction only — it computes features and returns. It does not
    know about modeling concerns (targets / splits); those belong to the
    downstream ml-task-builder.
    """
    _check()
    return _state["generator"].generate(
        input_csv=input_csv, out_dir=out_dir,
        uniprot_col=uniprot_col, smiles_col=smiles_col,
        protein_features=parse_bool(protein_features, True),
        molecule_features=parse_bool(molecule_features, True),
        use_3d=parse_bool(use_3d, False),
        include_features=_split_csv(include_features),
        exclude_features=_split_csv(exclude_features),
        random_state=int(random_state),
        cache_dir=cache_dir or None,
        drop_missing=parse_bool(drop_missing, True),
        sequence_timeout=int(sequence_timeout),
        use_feature_cache=parse_bool(use_feature_cache, True),
        add_embeddings=parse_bool(add_embeddings, False),
        embedding_model=embedding_model, embedding_level=embedding_level,
        embedding_device=embedding_device,
    )


def _feat_generate_protein(input_csv: str, out_dir: str, uniprot_col: str = "uniprot_id",
                           include_features: str = "", exclude_features: str = "",
                           use_feature_cache: bool = True, drop_missing: bool = True,
                           sequence_timeout: int = 30, cache_dir: str = ""):
    """Compute protein (UniProt) physicochemical features only; write ml_features output."""
    return _common_generate(
        input_csv, out_dir, uniprot_col=uniprot_col,
        include_features=include_features, exclude_features=exclude_features,
        use_feature_cache=use_feature_cache, drop_missing=drop_missing,
        sequence_timeout=sequence_timeout, cache_dir=cache_dir,
        protein_features=True, molecule_features=False, add_embeddings=False)


def _feat_generate_molecule(input_csv: str, out_dir: str, smiles_col: str = "SMILES",
                           use_3d: bool = False, include_features: str = "", exclude_features: str = "",
                           use_feature_cache: bool = True, drop_missing: bool = True,
                           random_state: int = 1412, cache_dir: str = ""):
    """Compute molecule (SMILES) RDKit descriptors only; write ml_features output."""
    return _common_generate(
        input_csv, out_dir, smiles_col=smiles_col, use_3d=use_3d,
        include_features=include_features, exclude_features=exclude_features,
        use_feature_cache=use_feature_cache, drop_missing=drop_missing,
        random_state=random_state, cache_dir=cache_dir,
        protein_features=False, molecule_features=True, add_embeddings=False)


def _feat_generate_embeddings(input_csv: str, out_dir: str, uniprot_col: str = "uniprot_id",
                             embedding_model: str = "esm2_t6_8M_UR50D",
                             embedding_level: str = "sequence", embedding_device: str = "cpu",
                             use_feature_cache: bool = True, drop_missing: bool = True,
                             sequence_timeout: int = 30, cache_dir: str = ""):
    """Compute ESM sequence embeddings only; write ml_features output."""
    return _common_generate(
        input_csv, out_dir, uniprot_col=uniprot_col,
        embedding_model=embedding_model,
        embedding_level=embedding_level, embedding_device=embedding_device,
        use_feature_cache=use_feature_cache, drop_missing=drop_missing,
        sequence_timeout=sequence_timeout, cache_dir=cache_dir,
        protein_features=False, molecule_features=False, add_embeddings=True)


def _feat_list_features():
    """List available protein / molecule feature names (no computation)."""
    _check()
    return _state["core_mod"].list_feature_names()


def _feat_construct(input_csv: str, out_dir: str, spec_path: str,
                    id_columns: str = "", target_columns: str = "",
                    drop_input_cols: bool = False):
    """Construct new features from in-table columns per a spec; write constructed.csv."""
    _check()
    return _state["core_mod"].construct_features(
        input_csv=input_csv, out_dir=out_dir, spec_path=spec_path,
        id_columns=id_columns, target_columns=target_columns,
        drop_input_cols=parse_bool(drop_input_cols, False))


def register(mcp) -> None:
    @mcp.tool()
    def feat_generate_protein(
        input_csv: str, out_dir: str, uniprot_col: str = "uniprot_id",
        include_features: str = "", exclude_features: str = "",
        use_feature_cache: bool = True, drop_missing: bool = True,
        sequence_timeout: int = 30, cache_dir: str = ""):
        """Compute protein (UniProt) physicochemical features only from a raw table; write ml_features features.csv."""
        _check()
        return _feat_generate_protein(
            input_csv, out_dir, uniprot_col, include_features, exclude_features,
            use_feature_cache, drop_missing, sequence_timeout, cache_dir)

    @mcp.tool()
    def feat_generate_molecule(
        input_csv: str, out_dir: str, smiles_col: str = "SMILES",
        use_3d: bool = False, include_features: str = "", exclude_features: str = "",
        use_feature_cache: bool = True, drop_missing: bool = True,
        random_state: int = 1412, cache_dir: str = ""):
        """Compute molecule (SMILES) RDKit descriptors only from a raw table; write ml_features features.csv."""
        _check()
        return _feat_generate_molecule(
            input_csv, out_dir, smiles_col, use_3d, include_features, exclude_features,
            use_feature_cache, drop_missing, random_state, cache_dir)

    @mcp.tool()
    def feat_generate_embeddings(
        input_csv: str, out_dir: str, uniprot_col: str = "uniprot_id",
        embedding_model: str = "esm2_t6_8M_UR50D",
        embedding_level: str = "sequence", embedding_device: str = "cpu",
        use_feature_cache: bool = True, drop_missing: bool = True,
        sequence_timeout: int = 30, cache_dir: str = ""):
        """Compute ESM sequence embeddings only from a raw table; write ml_features features.csv."""
        _check()
        return _feat_generate_embeddings(
            input_csv, out_dir, uniprot_col, embedding_model,
            embedding_level, embedding_device, use_feature_cache, drop_missing,
            sequence_timeout, cache_dir)

    @mcp.tool()
    def feat_list_features():
        """List available protein / molecule feature names without computing anything."""
        _check()
        return _feat_list_features()

    @mcp.tool(name="feat_construct")
    def feat_construct(
        input_csv: str, out_dir: str, spec_path: str,
        id_columns: str = "", target_columns: str = "",
        drop_input_cols: bool = False):
        """Construct new features from in-table columns per a JSON spec (one_hot / ratio / interaction / log1p / sqrt / polynomial); write constructed.csv."""
        _check()
        return _feat_construct(
            input_csv, out_dir, spec_path, id_columns, target_columns, drop_input_cols)


def http_routes() -> dict:
    return {
        "/feat_generate_protein": lambda p, b: _check() or _feat_generate_protein(
            p.get("input_csv", b.get("input_csv")),
            p.get("out_dir", b.get("out_dir")),
            p.get("uniprot_col", b.get("uniprot_col", "uniprot_id")),
            p.get("include_features", b.get("include_features", "")),
            p.get("exclude_features", b.get("exclude_features", "")),
            p.get("use_feature_cache", b.get("use_feature_cache", True)),
            p.get("drop_missing", b.get("drop_missing", True)),
            parse_int(p.get("sequence_timeout", b.get("sequence_timeout", 30)), name="sequence_timeout"),
            p.get("cache_dir", b.get("cache_dir", "")),
        ),
        "/feat_generate_molecule": lambda p, b: _check() or _feat_generate_molecule(
            p.get("input_csv", b.get("input_csv")),
            p.get("out_dir", b.get("out_dir")),
            p.get("smiles_col", b.get("smiles_col", "SMILES")),
            p.get("use_3d", b.get("use_3d", False)),
            p.get("include_features", b.get("include_features", "")),
            p.get("exclude_features", b.get("exclude_features", "")),
            p.get("use_feature_cache", b.get("use_feature_cache", True)),
            p.get("drop_missing", b.get("drop_missing", True)),
            parse_int(p.get("random_state", b.get("random_state", 1412)), name="random_state"),
            p.get("cache_dir", b.get("cache_dir", "")),
        ),
        "/feat_generate_embeddings": lambda p, b: _check() or _feat_generate_embeddings(
            p.get("input_csv", b.get("input_csv")),
            p.get("out_dir", b.get("out_dir")),
            p.get("uniprot_col", b.get("uniprot_col", "uniprot_id")),
            p.get("embedding_model", b.get("embedding_model", "esm2_t6_8M_UR50D")),
            p.get("embedding_level", b.get("embedding_level", "sequence")),
            p.get("embedding_device", b.get("embedding_device", "cpu")),
            p.get("use_feature_cache", b.get("use_feature_cache", True)),
            p.get("drop_missing", b.get("drop_missing", True)),
            parse_int(p.get("sequence_timeout", b.get("sequence_timeout", 30)), name="sequence_timeout"),
            p.get("cache_dir", b.get("cache_dir", "")),
        ),
        "/feat_list_features": lambda p, b: _check() or _feat_list_features(),
        "/feat_construct": lambda p, b: _check() or _feat_construct(
            p.get("input_csv", b.get("input_csv")),
            p.get("out_dir", b.get("out_dir")),
            p.get("spec_path", b.get("spec_path")),
            p.get("id_columns", b.get("id_columns", "")),
            p.get("target_columns", b.get("target_columns", "")),
            parse_bool(p.get("drop_input_cols", b.get("drop_input_cols", False)), False),
        ),
    }


if __name__ == "__main__":
    from utils.env import skill_bootstrap
    from utils.http_server import SkillServer
    SKILL_DIR, _ = skill_bootstrap(__file__)
    build(SKILL_DIR)
    SkillServer(register, http_routes, mcp_name="feature-generation", default_port=8761).run()
