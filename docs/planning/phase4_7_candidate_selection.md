# Phase 4.7: Candidate Selection for Production Path

**Date**: 2026-05-03
**Branch**: `nightly/phase4.7-autonomy`
**Based on**: Phase 4.5 (CNN1D INT8 board results) + Phase 4.6 (memsafe DS-CNN board results)

## 1. Production Candidates

Two models have crossed the board-proven latency threshold and are candidates for production evaluation:

### 1A. Latency Baseline Candidates

| Model | Arena | invoke_us | vs CNN1D Baseline | TFLite Size | Params |
|-------|-------|-----------|-------------------|-------------|--------|
| **CNN1D_SMALL_INT8** | 64 KB | 38,615 | 1.0x | 9,024 B | 3,880 |
| **CNN1D_TINY_INT8** | 64 KB | 38,619 | 1.0x | 9,040 B | 2,000 |

**Status**: Both are board-proven, identical latency (~38.6ms), same arena (64KB). CNN1D_SMALL and CNN1D_TINY are interchangeable from a latency standpoint. SMALL has slightly more capacity; TINY has fewer params.

**Use case**: Always-on sensing, minimum-latency event classification.

### 1B. DS-CNN Candidate

| Model | Arena | invoke_us | vs CNN1D Baseline | TFLite Size |
|-------|-------|-----------|-------------------|-------------|
| **dscnn_memsafe_tiny_stride4_int8** | 64 KB | 85,904 | 2.22x slower | ~64 KB |

**Status**: Board-proven at 64KB arena, 85.9ms invoke. Only 2.22x slower than CNN1D. Same arena as CNN1D, making it a drop-in replacement for the latency budget.

**Use case**: When DS-CNN's deeper feature extraction is needed for improved accuracy, at a 2.2x latency cost.

## 2. NOT Recommended

| Model | Reason |
|-------|--------|
| **DS-CNN_V2_TINY_INT8** | 340ms invoke, 128KB arena — dominated by dscnn_memsafe_stride2_int8 (170ms @ 128KB). Not competitive. |
| **dscnn_memsafe_micro_int8** | Dominated by dscnn_memsafe_tiny_stride4_int8 (same 64KB arena, 98.9ms vs 85.9ms). |
| **dscnn_memsafe_stride2_int8** | Requires 128KB arena (vs 64KB for stride4). If 128KB is acceptable, stride4 is faster at 64KB. This candidate only matters if 64KB stride4 accuracy is insufficient. |

## 3. What Is Known vs Unknown vs Unmeasured

### Board Latency Proven (this phase)

- CNN1D_SMALL_INT8: 38,615 us
- CNN1D_TINY_INT8: 38,619 us
- dscnn_memsafe_tiny_stride4_int8: 85,904 us
- dscnn_memsafe_micro_int8: 98,919 us
- dscnn_memsafe_stride2_int8: 170,700 us @ 128KB
- DS-CNN_V2_TINY_INT8: 340,380 us @ 128KB

### Accuracy Status: UNKNOWN / PENDING

All models need accuracy validation on real sensor data before production use. No accuracy numbers exist for any of these models on PAMAP2 or MHEALTH in the current branch.

| Dataset | CNN1D_SMALL_INT8 | CNN1D_TINY_INT8 | dscnn_memsafe_tiny_stride4_int8 |
|---------|------------------|-----------------|--------------------------------|
| PAMAP2 | **PENDING** | **PENDING** | **PENDING** |
| MHEALTH | **PENDING** | **PENDING** | **PENDING** |

### Energy: NOT MEASURED

No board-level energy measurements have been performed for any candidate. Energy estimates are based on literature values only (see `phase4_0b_energy_literature.md`). Production energy validation requires physical power measurement setup.

### Real Sensor Testing: NOT DONE

All board profiling was performed with synthetic/random input data. Real sensor data accuracy validation (PAMAP2/MHEALTH format) is pending.

## 4. Recommended Next Validation Step

**Priority 1: Validate dscnn_memsafe_tiny_stride4_int8 accuracy on PAMAP2 and MHEALTH**

**Rationale**: This is the primary new candidate introduced in Phase 4.6. If its accuracy is significantly better than CNN1D, it should replace CNN1D as the production model. If accuracy is comparable, CNN1D's 2.2x latency advantage is decisive.

**Secondary Priority**: Validate CNN1D_SMALL_INT8 or CNN1D_TINY_INT8 on PAMAP2/MHEALTH to establish the CNN1D baseline accuracy. Any DS-CNN accuracy claims require a CNN1D reference point.

## 5. Decision Framework

| Condition | Recommended Model | Rationale |
|-----------|-------------------|-----------|
| CNN1D accuracy is sufficient for the application | CNN1D_SMALL_INT8 | Lowest latency (38.6ms), proven INT8 performance |
| DS-CNN accuracy meaningfully exceeds CNN1D | dscnn_memsafe_tiny_stride4_int8 | Best DS-CNN candidate; 2.2x latency penalty may be acceptable for improved accuracy |
| dsCNN stride4 accuracy insufficient, 128KB budget available | dscnn_memsafe_stride2_int8 | Next-best DS-CNN; 170ms @ 128KB |
| Strict latency constraint (<50ms) | CNN1D_SMALL_INT8 or CNN1D_TINY_INT8 | Only candidates below 50ms |
| DS-CNN_V2_TINY_INT8 accuracy needed | **Do not use** | Dominated by stride2; use stride2 or stride4 instead |

## 6. Pending Actions

| Priority | Action | Owner |
|----------|--------|-------|
| HIGH | Accuracy-validate dscnn_memsafe_tiny_stride4_int8 on PAMAP2 | Server team |
| HIGH | Accuracy-validate CNN1D_SMALL_INT8 on PAMAP2 (baseline) | Server team |
| MEDIUM | Accuracy-validate dscnn_memsafe_tiny_stride4_int8 on MHEALTH | Server team |
| MEDIUM | Accuracy-validate CNN1D_SMALL_INT8 on MHEALTH (baseline) | Server team |
| LOW | Energy measurement setup for physical board validation | Hardware team |
| LOW | Real sensor data capture and classification test | Firmware team |
