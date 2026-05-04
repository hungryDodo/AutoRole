# Phase 4.16c Start State

**Branch:** `phase4.16c-trained-cnn1d-artifact`
**Created from:** `phase4.16a2-pamap2-cnn1d-artifact` (HEAD: `bfd414e`)
**Date:** 2026-05-04

## Phase 4.16a2 Blocker

Current artifact has `trained=false` — placeholder. Phase 4.16c trains real CNN1D_SMALL on PAMAP2.

## Training Plan

- **Python**: `/opt/conda/bin/python`
- **Dataset**: PAMAP2 at `/home/appuser/projects/datasets/pamap2`
- **Model**: CNN1D_SMALL architecture (same as Phase 4.14)
- **Split**: Subject-disjoint (train subjects 1-7, val 8, test 9)
- **Epochs**: 50 (subject-disjoint, should converge faster than LOSO)
- **Export**: .venv-tflite for INT8 TFLite conversion
- **Target artifact**: `firmware/.../model_data/cnn1d_small_pamap2_int8/`

## Layer 0 Subagents (3 parallel)

| # | Subagent | Goal |
|---|----------|------|
| A | Training-Agent | Train CNN1D_SMALL on PAMAP2, save checkpoint |
| B | TFLite-Export-Agent | Export trained model to INT8 TFLite, generate model_data.cc/h |
| C | Docs-Test-Agent | Validate metadata, run tests, commit+push |

## Start Time

2026-05-04T00:00 UTC