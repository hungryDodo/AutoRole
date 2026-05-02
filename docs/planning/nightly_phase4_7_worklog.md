# Phase 4.7 Nightly Autonomous Development — Worklog

**Start time:** 2026-05-02
**Branch:** `nightly/phase4.7-autonomy`
**Base:** `origin/phase4.6-windows-memsafe-board` (`104a3f8`)
**Server memsafe merge:** Already up-to-date (merge-base `749d115` is ancestor)
**HEAD:** `8cb45b0` (Cycle 3 commit)
**Conflicts:** None

## Phase 4.6 Windows Board Results (Authoritative)

| Model | Arena | invoke_us | Status |
|-------|-------|-----------|--------|
| CNN1D_SMALL_INT8 | 64KB | 38,615 | board-proven baseline |
| CNN1D_TINY_INT8 | 64KB | 38,619 | same latency, dispatch-bound |
| DS-CNN_V2_TINY_INT8 | 128KB | 340,380 | runs but slow |
| dscnn_memsafe_tiny_stride4_int8 | 64KB | 85,904 | **BEST DS-CNN so far** |
| dscnn_memsafe_micro_int8 | 64KB | 98,919 | good |
| dscnn_memsafe_stride2_int8 | 128KB | 170,700 | ok |

## Analyzer Calibration

- est 72KB → actual ≤64KB ✅
- est 144KB → actual ≤128KB ✅
- DS-CNN gap narrowed from 8.8x to 2.2x vs CNN1D_INT8

## Planned Cycles

Max 6 cycles. Stop conditions:
- /tmp/autorole_nightly_stop exists, OR
- local time ≥ 08:30, OR
- no meaningful progress in 2 consecutive cycles

## Cycle Log

### Cycle 1 (complete)
**HEAD:** `39238b6` — docs: Phase 4.6/4.7 Cycle 1

Tasks completed:
- [x] Task A: Reconcile Phase 4.6 board results → phase4_6_analyzer_calibration.md, updated findings.md, current_task.md
- [x] Task B: Pareto/frontier → phase4_6_pareto_update.md, phase4_7_candidate_selection.md
- [x] Task C: Memory-aware NAS next plan → phase4_7_memory_aware_nas_next_plan.md
- [x] Task D: Accuracy validation prep → phase4_7_accuracy_validation_plan.md
- [x] Task E: Literature review → phase4_7_literature_update.md (web search)
- [x] Task F: ESP-DL cleanup → phase4_7_espdl_parallel_route.md

### Cycle 2 (complete)
**HEAD:** `63df1ed` — docs: Phase 4.7 Cycle 2

Tasks completed:
- [x] Firmware/transport review (all 6 areas PASS)
- [x] Test health (104 tests pass, compileall clean, path hardcoding documented)
- [x] Accuracy pilot: **DS-CNN wins decisively** (macro_f1=0.9167 vs CNN1D=0.7563 on PAMAP2, +16.04pp)
- [x] Firmware review: all 6 areas PASS, no fixes needed

### Cycle 3 (complete)
**HEAD:** `8cb45b0` — feat: Phase 4.7 Cycle 3

Tasks completed:
- [x] Candidate YAML configs:
  - phase4_7_cnn1d_ultra_light.yaml (backbone_channels=8, depth=2)
  - phase4_7_dscnn_nano_stride2.yaml (backbone_channels=8, depth=2, int8)
  - phase4_7_shared_backbone_light.yaml (backbone_channels=16, depth=3)
- [x] Confirmed `generate_candidates.py` generates in-memory Python objects, not YAML
- [x] Updated worklog

## Key Findings So Far

### Accuracy (PAMAP2 bounded pilot, 5 epochs, seed=1)
| Model | macro_f1 | accuracy | params |
|-------|----------|----------|--------|
| CNN1D_SMALL | 0.7563 | 0.8497 | 17,164 |
| DS-CNN memsafe_stride4 | **0.9167** | 0.9216 | 12,826 |

**DS-CNN wins +16.04pp macro_f1 with fewer params.**

### Literature Highlights
- TinyTNAS (2024): CPU-based hardware-aware NAS with RAM/FLASH/MAC constraints — directly applicable
- TFLM active maintenance (1070+ commits), ESP32-S3 officially supported
- ESP-DL confirmed for ESP32-S3 but limited op coverage — TFLM better fit for 1D convolutions
- ESP-NOW: <10ms, 250B limit, low power — role announcements/heartbeats
- BLE/NimBLE: ~100ms, 500B — gateway/cross-floor
- WiFi UDP: ~5ms, 1400B, high power — bulk data only

### Pre-existing Test Failures (28 failures)
All from Phase 3.7/3.8/4.0 profile parsers — pre-existing, not introduced by Phase 4.4-v3.
Path hardcoding in test_phase4_4_v3d_modeldata_selection.py (11 instances /home/appuser/AutoRole/).

## Remaining Tasks

- [ ] Generate more candidate YAML configs from staged_search design space
- [ ] Investigate path hardcoding fix (safe: use dynamic repo root)
- [ ] Update Pareto table with accuracy results
- [ ] Update candidate_selection.md with accuracy results
- [ ] MHEALTH cross-dataset validation (if pipeline stable)
- [ ] CWRU dataset implementation
