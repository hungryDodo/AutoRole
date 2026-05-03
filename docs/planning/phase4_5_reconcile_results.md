# Phase 4.5 Reconcile: Unified Board Results

**Date:** 2026-05-02
**Branch:** phase4.5-reconcile (merged from server + Windows)

## Board-Proven Models (Windows — Authoritative)

| Model | Status | invoke_us | Arena | Heap Free | Label | conf_q | margin_q | Notes |
|-------|--------|-----------|-------|-----------|-------|--------|----------|-------|
| CNN1D_SMALL_INT8 | ✅ SUCCESS | 38,615 | 64KB | 266,944 | 0 | 62 | 47 | 2.24x faster than FP32 |
| CNN1D_TINY_INT8 | ✅ SUCCESS | 38,619 | 64KB | 266,944 | 7 | 21 | 0 | Same latency as SMALL |
| DS-CNN_V2_TINY_INT8 | ✅ SUCCESS | 340,380 | 128KB | 201,408 | 0 | 125 | 0 | 64KB insufficient |
| CNN1D_SMALL_FP32 | ✅ baseline | 86,606 | — | — | — | — | — | historical Phase 4.2c |

## Key Observations

### CNN1D INT8 vs FP32
- **Speedup: 2.24x** (38.6ms vs 86.6ms)
- **Binary size: 2.17x smaller** (9,024B vs 19,564B)
- **Input/output: 4x smaller** (INT8 vs FP32)
- Latency is interpreter dispatch-bound — SMALL and TINY have same latency despite 1.94x param difference

### DS-CNN v2 Tiny INT8
- **Runs at 128KB arena** (server analyzer predicted 288KB peak → BLOCKED)
- **8.8x slower than CNN1D INT8** (340ms vs 38.6ms)
- Slow due to depthwise separable conv dispatch overhead
- DS-CNN v2 SMALL not yet tested on Windows

## Speed Ranking (Board-Proven)

| Rank | Model | invoke_us | vs CNN1D INT8 |
|------|-------|-----------|--------------|
| 1 | CNN1D_SMALL_INT8 | 38,615 | 1.0x |
| 2 | CNN1D_TINY_INT8 | 38,619 | ~1.0x |
| 3 | DS-CNN_V2_TINY_INT8 | 340,380 | 8.8x slower |

## Role Protocol Smoke (Windows)

- Encode/decode: SUCCESS (16-byte round-trip)
- auction_tick/select_winner: stubs (NOT_IMPLEMENTED)

## Partition Status

- Using partitions.csv (1MB factory) — ~3% free (~30KB headroom)
- partitions_profiler.csv available but not used
- Adequate for INT8 single-model builds

## Server vs Windows Discrepancy

| Model | Server Analyzer | Windows Actual |
|-------|-----------------|---------------|
| DS-CNN_V2_TINY_INT8 | 288KB peak → BLOCKED | 128KB arena → SUCCESS |
| DS-CNN_V2_SMALL_INT8 | 288KB peak → BLOCKED | NOT TESTED |

See `phase4_5_analyzer_calibration_note.md` for analysis.