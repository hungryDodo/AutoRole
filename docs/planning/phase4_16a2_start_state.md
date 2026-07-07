# Phase 4.16a2 Start State

**Branch:** `phase4.16a2-pamap2-cnn1d-artifact`
**Created from:** `phase4.16a-preboard-hardening` (HEAD: `369901d`)
**Date:** 2026-05-04

---
## Phase 4.16a Key Blockers

| Blocker | Status |
|---------|--------|
| CNN1D artifact is [128,9] LEGACY | Must fix — Phase 4.16a2 goal |
| PAMAP2 parser outputs [100,27] | Confirmed shape |
| Board test uses legacy artifact | Would fail inference |

## Phase 4.16a2 Goal

Generate correct CNN1D_SMALL PAMAP2 [100,27] INT8 artifact for board test.

## Artifact Status

| Artifact | Shape | Status |
|----------|-------|--------|
| `cnn1d_small_int8/` | [128,9] legacy | NOT default |
| `cnn1d_small_pamap2_int8/` | [100,27] target | TO BE GENERATED |

## TFLite Environment

- `.venv-tflite` should be used for TFLite export
- ESP-IDF Python must NOT be polluted
- `/opt/conda/bin/python` for training/config inspection

## Layer 0 Subagents (6 parallel)

| # | Subagent | Writes to |
|---|----------|-----------|
| A | TFLite-Env-Agent | `docs/.../tflite_env/` |
| B | CNN1D-Export-Agent | `swarm_sense/export/`, `firmware/.../model_data/`, `docs/.../cnn1d_export/` |
| C | Artifact-Validation-Agent | `tools/`, `docs/.../artifact_validation/` |
| D | Firmware-Selection-Agent | `firmware/`, `docs/.../firmware_selection/` |
| E | Host-Smoke-Agent | `tools/`, `docs/.../host_smoke/` |
| F | Docs-Test-Agent | `docs/planning/`, `tests/` |

## Layer 0 Start Time

2026-05-04T00:00 UTC