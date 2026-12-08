---
name: machine-learning-workflow
description: |
  Orchestrates the end-to-end feature-engineering and modelling pipeline for a
  single small (<= 1 GB) tabular dataset: data discovery + visualization,
  prediction-target confirmation, coarse feature screening (keep / drop / expand
  / construct), feature expansion, train/test split, train-only feature
  selection, model-training strategy sign-off, and leakage-safe model training.
  Every compute is delegated to tool endpoints; this skill is server-less and
  only decides, aligns, and reports. The split happens before any imputation or
  feature selection so imputers, constructors, and selectors fit on training
  data only (zero leakage).
version: 0.6.0
kind: workflow
---

# Feature Engineering Workflow

## Overview

Guides an agent through the complete feature-engineering-to-modelling pipeline
for a dataset it has never seen. The pipeline walks from a first look at the
table all the way to trained, leakage-safe models, pausing for human decisions
at five high-risk gates (target confirmation, feature-set sign-off, split
strategy, feature-selection strategy, training strategy). All compute is
delegated to tool endpoints (see `bioai-skill-runtime` §3 for the
transport-neutral calling convention); this skill carries no server and only
decides, aligns, and reports.

The pipeline is **leak-free by construction**: the train/test split occurs
before imputation, feature construction, standardization, and selection. Every
stage that learns a statistic (imputation, one-hot levels, standardization,
feature selection) fits on the training partition and transforms the test
partition. There are two such fit points:

- **Step 7 (feature selection on the train set)** — impute + construct +
  standardize on `X_train` only, then run the selectors. No nested CV; the
  selected subset is what Step 9 trains on.
- **Step 9 (model training)** — inside every CV fold, impute + construct +
  standardize on that fold's train partition, then fit. The test fold is
  transformed by the same fitted pipeline.

## Pipeline

[CODE] Step 1 Discovery → [HUMAN] Step 2 Infer & confirm target → [HUMAN] Step 3 Screen & sign-off → [CODE] Step 4 Expand → [HUMAN] Step 5 Split strategy → [HUMAN] Step 6 FS strategy → [CODE] Step 7 Select features (train) → [HUMAN] Step 8 Training strategy → [CODE] Step 9 Train models

## Steps

| Step | Type | Reference |
|------|------|-----------|
| Step 1 — Data discovery & visualization | [CODE] | `references/step-01-discovery.md` |
| Step 2 — Infer & confirm prediction target | [HUMAN] | `references/step-02-infer-target.md` |
| Step 3 — Coarse feature screening & sign-off | [HUMAN] | `references/step-03-screen-features.md` |
| Step 4 — Expand & integrate features | [CODE] | `references/step-04-expand-integrate.md` |
| Step 5 — Recommend & confirm split strategy | [HUMAN] | `references/step-05-split-strategy.md` |
| Step 6 — Recommend & confirm feature-selection strategy | [HUMAN] | `references/step-06-fs-strategy.md` |
| Step 7 — Execute feature selection on train | [CODE] | `references/step-07-select-features.md` |
| Step 8 — Recommend & confirm training strategy | [HUMAN] | `references/step-08-training-strategy.md` |
| Step 9 — Train models (in-fold pipeline) | [CODE] | `references/step-09-train-models.md` |

## Working space

One root `<ws>` per dataset. Each step owns a subdirectory of `<ws>`, writes
only into it, and declares it in its own reference file — that step file is the
single source of truth for the path, so a directory can be renamed by editing
one file and a stage can be re-run in isolation. Stage directories that feed the
leak-free ML branch are numbered (`00_raw` → `05_selected`) so execution order
is self-evident; pure diagnostic outputs (figures, profiles) are unnumbered
because nothing downstream consumes them.

Two paths belong to the run as a whole rather than to any step:

| Path | Contents |
|---|---|
| `<ws>/scripts/` | thin glue scripts only — see `bioai-skill-runtime` §5 |
| `<ws>/README.md` | pipeline summary + the exact endpoint calls to reproduce the run |

## The construct-features concept

"Expand" (Step 5) and "construct" (Steps 4/7/9) are distinct operations:

- **Expand** — derive *new raw descriptors* from external identifiers
  (SMILES → RDKit descriptors, UniProt ID → protein physicochemical scalars,
  optionally ESM embeddings) via `feature-generation`. Deterministic per row, so
  it runs pre-split without leakage risk.
- **Construct** — engineer *new features from columns already in the table*
  (one-hot of categoricals, ratios, interactions, log/sqrt transforms,
  polynomial terms) via `feat_construct`. The agent decides *which* constructs to
  make in Step 4 and records them as a **construction spec** (an intermediate
  file). The spec is then applied exactly in Step 7 (on `X_train`) and in Step 9
  (inside every fold's train partition), so the same transforms are reproducible
  and never leak test statistics.

Construction is grouped with imputation and standardization (all three learn
per-partition statistics or per-partition levels) and is therefore executed
**after the split**, train-only in Step 7 and per-fold in Step 9 — never on the
whole table before splitting.
