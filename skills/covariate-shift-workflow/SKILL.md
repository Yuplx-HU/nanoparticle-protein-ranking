---
name: covariate-shift-workflow
description: |-
  End-to-end covariate-shift assessment for a grouped tabular dataset: detect
  whether shift is present, attribute it to features, produce publication-ready
  figures, and decide whether collecting more samples (a fixed budget) can
  eliminate it — all by orchestrating the atomic `covariate-shift` tool
  endpoints, with a human gate at the final go/no-go decision.
version: 0.2.0
kind: workflow
---

# Covariate-Shift Assessment Workflow

## Overview

Walks a grouped dataset (rows nested in papers / batches / sites) through a
covariate-shift audit: (1) detect, (2) attribute and draw the attribution chart,
(3) draw the group-coloured embedding, (4) probe whether more data helps and
draw the learning curve, (5) estimate the sample-size threshold, (6) conclude
with a human go/no-go on data collection. All compute is delegated to the
`covariate-shift` tool; this workflow is server-less and only decides and
reports.

## Pipeline

[CODE] Step 1 — Detect → [AGENT] Step 2 — Attribute → [CODE] Step 3 — Visualise → [CODE] Step 4 — Data value → [CODE] Step 5 — Sample threshold → [HUMAN] Step 6 — Conclude

## Working space

One root `<ws>` per dataset. The table under audit is `<ws>/rows.csv` with a
`<group_col>` (batch id) and `<feature_cols>` (feature columns). Steps 4–5
additionally require a numeric `<target_col>`. Figures land in `<ws>/figs`.

## Steps

| Step | Type | Reference |
|------|------|-----------|
| Step 1 — Detect covariate shift | [CODE] | `references/step-01-detect.md` |
| Step 2 — Attribute to features | [AGENT] | `references/step-02-attribute.md` |
| Step 3 — Visualise the shift | [CODE] | `references/step-03-visualise.md` |
| Step 4 — Probe whether more data helps | [CODE] | `references/step-04-data-value.md` |
| Step 5 — Estimate sample-size threshold | [CODE] | `references/step-05-sample-size.md` |
| Step 6 — Conclude & decide | [HUMAN] | `references/step-06-conclude.md` |