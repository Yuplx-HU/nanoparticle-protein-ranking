# bioai-lab-skills workspace

A small, self-contained skills-and-servers ecosystem for tabular data analysis and
machine-learning workflows. The repository keeps the reusable skills, their server
implementations, and concrete project workspaces in one place.

## Layout

| Path | Contents |
|---|---|
| `skills/` | Agent-facing skill instructions and workflow references. |
| `servers/` | Server implementations backing the skills. |
| `utils/` | Shared gateway/server utilities. |
| `gateway.py` | HTTP/MCP gateway that discovers `servers/*/server.py`. |
| `workspace/` | Concrete analysis projects; each project keeps its own data, code and stage outputs. |
| `requirements.txt` | One shared Python environment for skills, servers and workspaces. |

## Skills

| Skill | Purpose |
|---|---|
| `ml-task-builder` | Turn a raw table into a task definition and a data contract. |
| `data-exploration` | Profiling, missingness diagnosis and publication-grade EDA figures. |
| `data-imputation` | Missing-value imputation (MICE / kNN / iterative). |
| `data-transformation` | Scaling, encoding and distribution transforms. |
| `feature-generation` | Protein and molecule descriptors from sequences and SMILES. |
| `feature-selection` | LASSO / ElasticNet / SVM-RFE / RF / XGBoost ranking and consensus sets. |
| `traditional-ml-trainer` | Model training, hyper-parameter search and metrics. |
| `covariate-shift`, `covariate-shift-workflow` | Drift detection and the drift-aware workflow. |
| `machine-learning-workflow` | End-to-end stage order and decision gates. |
| `tabpfn-predictor` | End-to-end prediction with the trained PC-bond TabPFN model (raw pairs in, scores out). |
| `bioai-skill-runtime`, `safe-file-writing` | Runtime conventions and safe file writes. |

Each `skills/<name>/SKILL.md` is the entry point; detailed contracts live in its
`references/` directory. The matching implementation is `servers/<name>/server.py`.

## Workspace convention

A workspace project owns one root directory. Inside it:

- input data lives in a dedicated data directory;
- each processing step is numbered (`00_`, `01_`, ...);
- intermediate files sit directly in the step directory;
- code for that step sits in `<step>/scripts/`;
- figures for that step sit in `<step>/figures/`;
- shared Python helpers sit in `<project>/lib/`.

The concrete layout of a project is documented in its own `README.md`.

## Environment

Python 3.11 is recommended.

```bash
conda create -n npr python=3.11 --override-channels -c conda-forge
conda activate npr
pip install -r requirements.txt
```

RDKit, Mordred and Biopython are easiest to install from conda-forge:

```bash
conda install -c conda-forge rdkit mordred biopython
```

## Gateway

Start the gateway from the repository root:

```bash
python gateway.py --http --port=8761
```

The gateway discovers each `servers/*/server.py` automatically. Individual servers
can also be run directly from their own directory.

## Using the TabPFN predictor

`servers/tabpfn-predictor` serves the model fitted on PC-bond's training split.
It is self-contained: the fitted TabPFN, the frozen feature transform, fitted
feature transform and the training-time feature generators live in
`servers/tabpfn-predictor/`. A call
takes a raw pair table (the `00_raw/pairs.csv` schema); the server runs the frozen
feature pipeline and scores it. No workspace, feature preparation, reference set
or retraining is required.

```bash
# standalone HTTP service
python servers/tabpfn-predictor/server.py --http --port=8762

curl -X POST http://127.0.0.1:8762/tabpfn_predict \
  -H "Content-Type: application/json" \
  -d '{"input_csv": "pairs.csv", "truth_csv": "units_truth.csv", "out_csv": "scored.csv"}'
```

```python
import sys; sys.path.insert(0, "servers/tabpfn-predictor")
import core
core.predict_pairs("pairs.csv", truth_csv="units_truth.csv", out_csv="scored.csv")
print(core.model_info()["n_outer_train"])   # 264
```

Each row is one ordered pair (A, B) from the same batch; the response returns
`p = P(A binds more strongly than B)`. The mirror direction is derived
automatically; `truth_csv` adds top1 / down1 / Kendall tau-b / Spearman.
`tabpfn_model_info` reports the model's source, training split and artifact md5s.
See `skills/tabpfn-predictor/SKILL.md` for the full contract.
