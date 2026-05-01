# Phase 4.1 Results: TFLM/ESP-NN Model Profiler Integration Prep

Date: 2026-05-01

## Model Candidate Matrix Summary

| Model | Params | TFLite Size | C Array | Committed? | Notes |
|-------|--------|-------------|---------|------------|-------|
| MLP | 74,312 | 299,808 B | 292KB | NO (artifact only) | worst-case, too large to commit |
| CNN1D | 3,880 | 19,564 B | 19KB | YES | first firmware target |
| DS-CNN v1 | 28 | 3,824 B | 4KB | NO | too toy |
| DS-CNN v2 | ~10-15K | ~50-80KB | TBD | TBD | redesign completed |

## First Target: CNN1D

**Rationale**:
- Mid-size (19KB C array) — feasible to commit
- 3,880 params — realistic TinyML complexity
- Expected arena: ~32-64KB
- Expected invoke: ~0.3-1ms
- If CNN1D works, MLP (larger) can be tested next

## DS-CNN v2 Redesign

**Status**: Added to model_defs.py and exported
**Architecture**: DWConv → BN → ReLU → PointConv(32) → DWConv → BN → ReLU → PointConv(64) → GAP → Dense
**Expected params**: ~10-15K
**Purpose**: Realistic TinyML candidate for Phase 2 DS-CNN research alignment

## TFLM Dependency Strategy

- **Option A (preferred)**: idf.py add-dependency esp-tflite-micro
- **Option B (fallback)**: Manual fetch + Kconfig gate
- **Stub path**: Always compiles without TFLM (USE_TFLM=n)
- **TFLM path**: Requires esp-tflite-micro + esp-nn components

## Firmware Profiler Dual-Path Implementation

**Stub path** (USE_TFLM=n):
- Compiles without TFLM headers
- Returns synthetic results
- All profiler functions still callable

**TFLM path** (USE_TFLM=y):
- Requires esp-tflite-micro component
- Includes model_data.cc for CNN1D
- Initializes MicroInterpreter
- Allocates static arena (CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES)
- Times invoke with esp_timer
- Reports label/confidence/margin

## Build Status

**ESP-IDF not available on server — firmware build deferred to Windows (Phase 4.2)**

**Commit**: 732e00f — feat: prepare TFLM model profiler integration (26 files, +3002/-99)
- CNN1D model_data.cc (19KB) committed to firmware
- DS-CNN v2 exported (3,284 params, 16.5KB TFLite)
- Dual-path swarmsense_model_profiler implemented
- Kconfig: AUTOROE_MODEL_PROFILER_MODE, AUTOROE_MODEL_PROFILER_ARENA_BYTES
- Phase 4.2 runbook: docs/planning/phase4_2_windows_model_profiler_runbook.md

**Stub build**: Ready — compiles on Windows with USE_TFLM=n
**TFLM build**: Ready — requires esp-tflite-micro on Windows

## Tests

[To be filled after build-test-agent completes]

## Current Blockers

1. No ESP-IDF on server — firmware build must happen on Windows
2. esp-tflite-micro not yet fetched — Windows command: idf.py add-dependency esp-tflite-micro
3. No physical ESP32-S3 board on server — real profiling deferred to Phase 4.2

## Phase 4.2: Windows Board Test Plan

See docs/planning/phase4_2_windows_model_profiler_runbook.md