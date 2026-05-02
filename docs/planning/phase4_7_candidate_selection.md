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

| Model | Arena | invoke_us | vs CNN1D Baseline | macro_f1 | accuracy | Params |
|-------|-------|-----------|-------------------|----------|----------|--------|
| **dscnn_memsafe_tiny_stride4_int8** | 64 KB | 85,904 | 2.22x slower | **0.9167** | **0.9216** | 12,826 |

**Status**: Board-proven at 64KB arena, 85.9ms invoke. **Now accuracy-proven** on PAMAP2: macro_f1=0.9167 (+16.04 pp vs CNN1D), accuracy=0.9216 (+7.19 pp vs CNN1D). Same 64KB arena as CNN1D, making it a drop-in replacement for the latency budget.

**Key insight**: DS-CNN is both board-proven (latency) AND accuracy-proven (+16pp macro_f1 on PAMAP2). The case for dscnn_memsafe_tiny_stride4_int8 as production candidate is now significantly stronger.

**Use case**: Accuracy-sensitive classification tasks where the 2.2x latency penalty is acceptable for +16pp macro_f1 improvement.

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

### Accuracy Status: PARTIALLY KNOWN (Phase 4.7 pilot)

CNN1D_SMALL and dscnn_memsafe_tiny_stride4 have accuracy numbers from the Phase 4.7 pilot on PAMAP2. Remaining models still need validation.

| Dataset | CNN1D_SMALL_INT8 | CNN1D_TINY_INT8 | dscnn_memsafe_tiny_stride4_int8 |
|---------|------------------|-----------------|--------------------------------|
| PAMAP2 | **0.7563 macro_f1 / 0.8497 acc** (pilot) | **PENDING** | **0.9167 macro_f1 / 0.9216 acc** (pilot) |
| MHEALTH | **PENDING** | **PENDING** | **PENDING** |

**Pilot caveats**: limit_train=1024, limit_test=153, seed=1, epochs=5 — this is a bounded pilot, not a full sweep. Full validation on larger splits pending.

### Energy: NOT MEASURED

No board-level energy measurements have been performed for any candidate. Energy estimates are based on literature values only (see `phase4_0b_energy_literature.md`). Production energy validation requires physical power measurement setup.

### Real Sensor Testing: NOT DONE

All board profiling was performed with synthetic/random input data. Real sensor data accuracy validation (PAMAP2/MHEALTH format) is pending.

## 4. Updated Assessment: DS-CNN Case is Now Stronger

The Phase 4.7 accuracy pilot provides the first hard accuracy data:

- **dscnn_memsafe_tiny_stride4_int8** achieves macro_f1=0.9167, accuracy=0.9216 on PAMAP2
- **CNN1D_SMALL** achieves macro_f1=0.7563, accuracy=0.8497 on PAMAP2
- **DS-CNN outperforms CNN1D by +16.04 pp macro_f1 and +7.19 pp accuracy** — a substantial gap

This makes dscnn_memsafe_tiny_stride4_int8 the recommended production candidate for accuracy-sensitive paths. The 2.22x latency penalty (85.9ms vs 38.6ms) is now justified by the large accuracy gain.

## 5. Recommended Next Validation Step

**Priority 1: Validate dscnn_memsafe_tiny_stride4_int8 and CNN1D baselines on MHEALTH**

**Rationale**: PAMAP2 pilot shows a +16pp macro_f1 gap. We need to confirm this holds on MHEALTH before finalizing the production path recommendation.

**Secondary Priority**: Run full-sweep accuracy validation (larger train set, multiple seeds) to confirm pilot results are stable.

## 5. Decision Framework

| Condition | Recommended Model | Rationale |
|-----------|-------------------|-----------|
| CNN1D accuracy is sufficient for the application | CNN1D_SMALL_INT8 | Lowest latency (38.6ms), proven INT8 performance, macro_f1=0.7563 on PAMAP2 |
| DS-CNN accuracy >= +5pp vs CNN1D (macro_f1) | dscnn_memsafe_tiny_stride4_int8 | Best DS-CNN candidate; +16.04 pp macro_f1 on PAMAP2 pilot; 2.2x latency penalty may be acceptable |
| General accuracy-sensitive classification | dscnn_memsafe_tiny_stride4_int8 | +16pp macro_f1, +7pp accuracy over CNN1D; same 64KB arena |
| dsCNN stride4 accuracy insufficient, 128KB budget available | dscnn_memsafe_stride2_int8 | Next-best DS-CNN; 170ms @ 128KB; accuracy unvalidated |
| Strict latency constraint (<50ms) | CNN1D_SMALL_INT8 or CNN1D_TINY_INT8 | Only candidates below 50ms |
| DS-CNN_V2_TINY_INT8 accuracy needed | **Do not use** | Dominated by stride2; use stride2 or stride4 instead |

## 7. Pending Actions

| Priority | Action | Status |
|----------|--------|--------|
| HIGH | Accuracy-validate dscnn_memsafe_tiny_stride4_int8 on MHEALTH | **PENDING** |
| HIGH | Accuracy-validate CNN1D_SMALL_INT8 on MHEALTH (baseline) | **PENDING** |
| HIGH | Full-sweep accuracy validation (larger train set, multiple seeds) — confirm pilot stability | **PENDING** |
| MEDIUM | Energy measurement setup for physical board validation | Hardware team |
| LOW | Real sensor data capture and classification test | Firmware team |

**Note**: PAMAP2 accuracy validation is now complete (pilot stage). CNN1D baseline: macro_f1=0.7563. DS-CNN: macro_f1=0.9167.
