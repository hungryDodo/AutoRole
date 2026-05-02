# Phase 4.5 Reconcile: Memory-Safe DS-CNN Candidates

**Date:** 2026-05-02
**Branch:** phase4.5-reconcile (merged)

## All 4 Memory-Safe DS-CNN Candidates (from server branch e9896b4)

| Candidate | Est. Peak | model_data | Windows Status | Priority |
|-----------|-----------|------------|----------------|----------|
| dscnn_memsafe_micro_int8 | 72KB | YES | NOT TESTED | **HIGH** |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | YES | NOT TESTED | **HIGH** |
| dscnn_memsafe_stride2_int8 | 144KB | YES | NOT TESTED | MEDIUM |
| dscnn_memsafe_early_pool_int8 | 144KB | NO (architectural proxy) | NOT TESTED | LOW |

## Original DS-CNN v2 (from Phase 4.4-v3c)

| Model | Est. Peak | Windows Actual | Status |
|-------|-----------|-----------------|--------|
| DS-CNN_V2_SMALL_INT8 | 288KB | NOT TESTED | pending |
| DS-CNN_V2_TINY_INT8 | 288KB | 128KB arena WORKS | slow but functional |

**Key insight:** DS-CNN_V2_TINY ran at 128KB despite 288KB peak estimate. Memsafe candidates at 72KB estimated peak are expected to work at 64KB-96KB.

## Selected for Next Windows Run

1. **dscnn_memsafe_micro_int8** (72KB peak) — combined stride2 + reduced channels
2. **dscnn_memsafe_tiny_stride4_int8** (72KB peak) — aggressive stride4

Test plan:
- Build with 64KB arena → expect PASS
- Build with 96KB arena → expect PASS (margin)
- Record: actual_min_arena, invoke_us, heap, label/confidence/margin

## Comparison Table (All DS-CNN Family)

| Model | Est. Peak | Actual Arena | invoke_us | vs CNN1D_INT8 |
|-------|-----------|--------------|-----------|---------------|
| DS-CNN_V2_TINY_INT8 (orig) | 288KB | 128KB | 340,380 | 8.8x slower |
| dscnn_memsafe_stride2_int8 | 144KB | TBD | TBD | TBD |
| dscnn_memsafe_micro_int8 | 72KB | TBD | TBD | TBD |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | TBD | TBD | TBD |

## Next Runbook

See `phase4_6_windows_memsafe_dscnn_runbook.md` for Windows test instructions.

## ESP-DL Route Note

These memsafe candidates are also candidates for ESP-DL parallel feasibility route (from Phase 4.4-v3d):
- BatchNorm folding required (DS-CNN architecture)
- CNN1D_INT8 is simpler ESP-DL spike candidate (no BN)
- ESP-DL not blocking TFLM — parallel comparison route only