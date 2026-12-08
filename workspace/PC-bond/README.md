# PC-bond workspace

Pipeline workspace for within-batch ranking of nanoparticle–protein binding constants.
The source records are kept in `dataset/`; each numbered stage holds its own
intermediate files, code (`scripts/`) and figures (`figures/`).

## Environment

The shared environment lives at the repository root. Activate it before running
anything:

```bash
conda activate npr
```

Dependencies are described only in `../../requirements.txt`; this workspace does not
carry a separate requirements file.

## Layout

| Path | Contents |
|---|---|
| `dataset/` | Source records: `PC-bond.csv` plus one `<doi>/data.csv` per publication. |
| `lib/` | Shared helpers used by several stages. |
| `00_raw/` | Unit table and pair table built from `dataset/`. |
| `01_discovery/` | Field coverage, missingness, outlier diagnostics, dataset figures. |
| `02_screen/` | Coarse feature decisions and construction spec. |
| `03_expanded/` | Protein and molecule descriptors, integrated pair features. |
| `04_split/` | Batch, source and protein splits with inner folds. |
| `05_selected/` | Consensus feature sets (`c08`, `c12`, `c16`, `c20`) and feature figures. |
| `06_models/` | Training, hyperparameter search, baselines, summary tables and figures. |
| `07_interpretation/` | TreeSHAP outputs, SHAP figures and provenance diagnostics. |
| `08_audit/` | Refit checks against stored summaries. |

Model outputs are unified under `06_models/`:

- `06_models/summary.csv` — main grid;
- `06_models/hpo/<strategy>/` — non-Bayesian search results;
- `06_models/pred/` — stored test predictions;
- `06_models/tables/` — table exports;
- `06_models/figures/` — model and baseline figures;
- `06_models/shap/` — fitted model objects used by the interpretation stage.

## Pipeline

Run scripts from `workspace/PC-bond` or from the repository root; each script resolves
its own paths.

```bash
python 00_raw/scripts/build_raw.py
python 01_discovery/scripts/profile_dataset.py
python 01_discovery/scripts/littles_mcar.py
python 01_discovery/scripts/outliers.py
python 01_discovery/scripts/fig_dataset_data.py
python 01_discovery/scripts/plot_dataset_panels.py
python 02_screen/scripts/screen_features.py
python 03_expanded/scripts/expand_integrate.py
python 04_split/scripts/split_pair_key.py
python 04_split/scripts/split_batch.py
python 04_split/scripts/split_source.py
python 04_split/scripts/split_protein_folds.py
python 04_split/scripts/split_overlap.py
python 05_selected/scripts/select_generic.py --split batch_cv
python 05_selected/scripts/select_generic.py --split source_cv
python 05_selected/scripts/select_conditions.py
python 05_selected/scripts/export_consensus.py
python 05_selected/scripts/fig_features_data.py
python 05_selected/scripts/plot_feature_panels.py
python 06_models/scripts/train_grid.py --help
python 06_models/scripts/train_grid.py --search bayes --out 06_models
python 06_models/scripts/train_grid.py --search grid --out 06_models/hpo/grid
python 06_models/scripts/train_grid.py --search random --out 06_models/hpo/random
python 06_models/scripts/train_grid.py --search optuna --out 06_models/hpo/optuna
python 06_models/scripts/train_grid.py --search nosearch --out 06_models/hpo/nosearch
python 06_models/scripts/dump_test_predictions.py
python 06_models/scripts/baselines.py
python 06_models/scripts/baseline_strata.py
python 06_models/scripts/summarize_grid.py
python 06_models/scripts/summarize_strata.py
python 06_models/scripts/paper_tables.py
python 06_models/scripts/compare_hpo.py
python 06_models/scripts/plot_classification.py
python 06_models/scripts/plot_ranking.py
python 06_models/scripts/plot_baselines.py
python 07_interpretation/scripts/fit_shap_models.py
python 07_interpretation/scripts/compute_shap.py
python 07_interpretation/scripts/plot_shap_global.py
python 07_interpretation/scripts/plot_shap_case.py
python 08_audit/scripts/refit_check.py
```

Training is the expensive part; the stored summaries and predictions make tables and
figures reproducible without retraining. The full model grid can be rerun later with
`06_models/scripts/train_grid.py`.

`03_expanded/scripts/expand_integrate.py` calls the feature-generation server through
the gateway. If descriptors need to be recomputed, start the gateway from the
repository root first:

```bash
python gateway.py --http --port=8761
```

## Reusing the trained model

The pairwise ranker does not need to be retrained to be used. The trained TabPFN
and the entire frozen feature pipeline are served from the repository root:

```bash
python ../../servers/tabpfn-predictor/server.py --http --port=8762
```

The service packages the model fitted on the 264-row outer_train of c16 /
`pair_key_strict` / `set_3`, together with the training-time feature generators
and fitted feature transform. It takes a raw pair table in the `00_raw/pairs.csv`
schema and returns probabilities and (with ground truth) ranking metrics. It
does not read this workspace; use its own pair table to reproduce the numbers
stored in `06_models/summary.csv`.
See `../../skills/tabpfn-predictor/SKILL.md`.

## Notes

- `lib/` is shared by several stages and is the only storage location for shared
  helper code.
- Stage data is written directly under each numbered directory; code and figures are
  kept in the `scripts/` and `figures/` subdirectories.
- The gateway and servers used for descriptor generation live at the repository root
  under `servers/`.
