# Phase 4.3: Hardware-Aware Scheduler Characterization + Dual Runtime + Memory-Aware NAS

**Date**: 2026-05-02
**Status**: IN PROGRESS
**Preceding Phase**: Phase 4.2c (COMPLETED — CNN1D small board-proven, DS-CNN v2 float32 RAM-blocked)

## Phase 4.3 Goals

Establish the co-design loop:
- model search → graph memory analysis → runtime characterization → board profiling → scheduler design

Dual runtime strategy:
- TFLM + ESP-NN (INT8-first)
- ESP-DL + ESP-PPQ (alternative backend)

## Workstreams (8 parallel)

| # | Agent | Focus |
|---|-------|-------|
| 1 | tflm-espnn-agent | TFLM+ESP-NN INT8 export pipeline |
| 2 | espdl-espppq-agent | ESP-DL+ESP-PPQ feasibility + minimal接入 |
| 3 | scheduler-characterization-agent | Characterization schema + runtime interface |
| 4 | peak-memory-agent | TFLite graph memory analyzer + TFLM recording allocator |
| 5 | nas-search-agent | Memory-aware structured search framework |
| 6 | psram-offload-agent | PSRAM hot/cold expert offload + memory policy |
| 7 | partition-comm-agent | Partition table redesign + communication protocol baseline |
| 8 | synthesis-docs-test-agent | Integration, docs, tests, commit/push |

## Key Constraints

- No TensorFlow in main Python env — use .venv-tflite for TFLite conversion
- No .venv-tflite/ in git
- No build artifacts, no large raw logs
- No hardcoded Windows COM ports or absolute paths
- Server-side: build-level validation only (no real board latency tests this phase)

## Phase 4.3 Outputs

1. `docs/planning/phase4_3_design_overview.md`
2. `docs/planning/phase4_3_tflm_espnn_int8_plan.md` + INT8 artifacts
3. `docs/planning/phase4_3_espdl_espppq_feasibility.md`
4. `docs/planning/phase4_3_scheduler_characterization.md` + `swarm_sense/analysis/model_profile_schema.py`
5. `swarm_sense/analysis/tflite_memory_analyzer.py`
6. `docs/planning/phase4_3_tflm_memory_recording_plan.md`
7. `swarm_sense/search/` (search space + generate candidates + score)
8. `docs/planning/phase4_3_memory_aware_search_plan.md`
9. `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/` (skeleton)
10. `docs/planning/phase4_3_psram_hot_cold_expert_plan.md`
11. `firmware/esp32s3_swarmsense/partitions_profiler.csv` + `partitions_release.csv`
12. `docs/planning/phase4_3_partition_design.md`
13. `firmware/esp32s3_swarmsense/components/swarmsense_transport_udp/` (skeleton)
14. `docs/planning/phase4_3_communication_protocol_plan.md`
15. `docs/planning/phase4_3_unified_experiment_matrix.md` + CSV templates
16. Tests: `tests/test_phase4_3_*.py`
17. Updated `current_task.md`, `progress.md`, `findings.md`

## Phase 4.2c Board Results (reference)

| Model | Status | invoke_us | arena | free_heap | binary |
|--------|--------|-----------|-------|-----------|--------|
| CNN1D small | BOARD-PROVEN | 86,606 | 64KB | 266,944 | ~987KB |
| DS-CNN v2 small | RAM-blocked (FP32) | N/A | N/A | N/A | ~980KB |

Root cause: DS-CNN v2 float32 peak tensor ~295KB > ESP32-S3 internal DRAM ~284KB

## Next Phases

- **Phase 4.4**: Generate INT8 candidate models, server-side accuracy + latency estimation
- **Phase 4.5**: Windows batch board profiling with TFLM arena/heap profiling + latency calibration