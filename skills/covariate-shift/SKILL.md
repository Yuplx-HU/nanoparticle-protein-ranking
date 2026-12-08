---
name: covariate-shift
description: |-
  Detect, quantify and attribute covariate shift in grouped tabular data
  (rows nested in papers / batches / sites), and estimate whether collecting
  more samples can close the gap. Nine atomic endpoints: a domain
  discriminator, per-feature ICC, single-feature attribution, a kNN overlap
  measure, a cross-group learning curve, a sample-size threshold estimate, and
  three publication-quality figures (group-coloured embedding, feature
  attribution bars, learning curve).
version: 0.1.0
kind: tool
---

# Covariate-Shift Diagnostics

## Overview

Checks whether the feature distribution is interchangeable with a group label
(the classic covariate-shift signature: features that leak the group/batch
identity), ranks which features drive the shift, and estimates whether adding
more same-distribution samples can fix it. Input is one grouped table; the
group column is the batch/domain id (e.g. a paper, dataset, or site). Each
endpoint runs one method and returns a self-describing dict; the group-coloured
embedding writes figures.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| Detect | Domain discriminator + per-feature ICC (is there shift, and how much per feature) | `references/detect.md` |
| Attribute | Single-feature group-classification + kNN cross-group overlap (which features drive it) | `references/attribution.md` |
| Data value | Cross-group learning curve + sample-size threshold estimate (does more data help) | `references/data-value.md` |
| Visualization | Group-coloured 2-D embedding (PCA / t-SNE) | `references/visualization.md` |

> Each module above is self-contained. Read the reference file for the
> endpoint's params, output structure, usage examples, and error explanations.