---
name: ml-task-builder
description: 'Build per-target train/test-split tasks from feature-engineered data. Consumes the ml_features contract (features.csv) and produces ml_training_task dirs that traditional-ml-trainer consumes. Targets are supplied via the `targets` input. Classification uses stratified split; regression uses shuffle split.

  '
version: 0.2.0
kind: tool
---

# ML Task Builder

Split imputed + feature-engineered tabular data into one training task per target column.

## Overview

This skill turns a single wide feature table (samples × features + target columns) into one `ml_training_task` directory per target. Each task holds a stratified (classification) or shuffled (regression) train/test split plus a `task.json` descriptor. It performs NO imputation or feature engineering — the input must already be clean and complete. The split ratio, seed, and task-group label are all owned by this skill and are never read from upstream metadata, so the builder stays decoupled from its producer.

## Modules

| Module | Purpose | Reference |
|--------|---------|-----------|
| Task building | Split a feature table into per-target train/test tasks; list built tasks | `references/task-building.md` |

## Data Contract

Input: `ml_features` (features.csv). Output: `ml_training_task` (per-target task dirs). Must be imputed + engineered; builder does NOT impute or engineer. Targets come from the `targets` input.
