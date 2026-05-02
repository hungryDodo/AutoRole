# Phase 4.4-v3d Parallel Worklog

**Branch:** phase4.4-v3d-server-memsafe (from origin/main@f4d5d2f)
**Started:** 2026-05-02
**Team:** phase4_4_v3d

## Agent Assignments

| # | Agent | Task | Status |
|---|-------|------|--------|
| 1 | espdl-agent | Task E: ESP-DL parallel feasibility route | in_progress |
| 2 | dscnn-agent | Task B: DS-CNN failure analysis | in_progress |
| 3 | nas-agent | Task F: Update NAS/search strategy | in_progress |
| 4 | docs-test-agent | Task G+H+I: Tests, docs, commit | completed |
| 5 | candidate-agent | Task D: Board candidates + model_data | pending (waits 2,7) |
| 7 | memsafe-agent | Task C: Generate memory-safe candidates | pending |

## DS-CNN Peak Tensor Root Cause (preliminary)

DS-CNN v2 peak tensor (1, 128, 9, 64) = 294,912 bytes (288 KB) comes from:
- After DWConv1 + PWConv1 + ReLU: (1, 64, 128) — 32KB
- After DWConv2 + PWConv2 + ReLU: (1, 128, 64) — 288KB ← peak
- INT8 quantization reduces weight storage but NOT activation tensor shape

Architecture comparison:
- CNN1D: Conv→(1,128,32), Conv→(1,128,32), GAP→(1,1,1,32) — peak 16KB
- DS-CNN v2: DWConv→(1,9,128), PWConv→(1,64,128), DWConv→(1,64,64), PWConv→(1,128,64) — peak 288KB

Key insight: DS-CNN v2 maintains 128 time steps through both blocks. CNN1D reduces spatial dims early via strided conv.

## Candidate Strategies

| Strategy | Mechanism | Est. Peak |
|----------|-----------|-----------|
| stride2 at first DWConv | 128→64 time steps | ~144KB |
| early pooling after first conv | 128→64 time steps | ~144KB |
| stride4 at first DWConv | 128→32 time steps | ~72KB |
| filters 64→32 | 4x reduction | ~72KB |
| stride2 + filters 64→32 | combined | ~36KB |
| short_window (64 input) | 128→64 | ~144KB |

## ESP-DL Route Correction

Current status: Marked "NO branch" in phase4_3_espdl_espppq_feasibility.md
Target status: "parallel feasibility route"
- Not blocking TFLM mainline
- Future comparison backend
- Needs: BatchNorm folding, toolchain setup
- Spike: test CNN1D and a memsafe DS-CNN candidate on ESP-DL

## Model Selection Priority

1. CNN1D small/tiny INT8: 16KB peak — board-ready (from Phase 4.4-v3c)
2. dscnn_memsafe_stride2_int8: ~144KB peak — next board candidate
3. dscnn_memsafe_micro_int8: ~72KB peak — preferred if achievable
4. dscnn_memsafe_tiny_stride4_int8: ~72KB peak — alternative

## Search Strategy Update

DS-CNN v2 original: marked memory_blocked
CNN1D small/tiny INT8: marked board_priority_baseline
Memory-safe DS-CNN: in pipeline for next board test round

Memory bonus scoring:
- peak < 64KB: +0.1
- peak < 128KB: +0.05
- peak > 128KB: blocked (cannot select for board)

## Agent Communication

- dscnn-agent → team-lead: complete Task 2 → notify
- memsafe-agent → team-lead: complete Task 7 → notify
- espdl-agent → team-lead: complete Task 1 → notify
- nas-agent → team-lead: complete Task 3 → notify
- candidate-agent → team-lead: complete Task 5 (after 2,7 done) → notify
- docs-test-agent → team-lead: complete Task 6

## Commit Plan

Will commit all Phase 4.4-v3d changes to branch phase4.4-v3d-server-memsafe.
Do NOT push main.
Push to: origin/phase4.4-v3d-server-memsafe