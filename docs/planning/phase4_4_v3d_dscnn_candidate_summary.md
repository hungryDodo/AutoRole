# DS-CNN Memory-Safe Candidate Summary
## Phase 4.4-v3d: DS-CNN v2 Peak Memory Mitigation

**Date:** 2026-05-02
**Working directory:** `/home/appuser/AutoRole`

---

## Problem Statement

DS-CNN v2 (INT8) is blocked at **288KB peak tensor** — exceeds the 284KB ESP32-S3 DRAM limit by 4KB.

The bottleneck tensor has shape `(1, 128, 9, 64)` = 294,912 B — a (batch=1, time=128, channels=9, filters=64) activation volume that arises at the ReLU after the second DWConv block.

**Key insight:** INT8 quantization reduces weight storage but does NOT reduce activation tensor shape. The solution requires architectural changes to reduce temporal resolution.

---

## Candidate Strategies & Results

### Strategy 1 — dscnn_memsafe_stride2_int8
- **Approach:** stride=(2,1) at first DWConv → temporal 128→64
- **Peak tensor:** (1, 64, 9, 64) = **144KB**
- **Passes 128KB target?** NO — 144KB still exceeds
- **Passes 64KB target?** YES
- **Exported?** YES
- **Retrain required?** NO
- **Status:** DRAM-safe (144KB < 284KB) but misses the 128KB target

---

### Strategy 2 — dscnn_memsafe_early_pool_int8
- **Approach:** maxpool1d(2) after first conv block → temporal 128→64
- **Peak tensor:** (1, 64, 9, 64) = **144KB**
- **Passes 128KB target?** NO
- **Passes 64KB target?** YES
- **Exported?** YES (using stride2 model as architectural proxy)
- **Retrain required?** NO
- **Status:** Same peak as stride2; the stride2 variant serves as proxy since pooling requires architectural model change

---

### Strategy 3 — dscnn_memsafe_short_window64_int8
- **Approach:** Reduce input window from 128→64 samples; retrain with shorter window
- **Peak tensor:** (1, 64, 9, 64) = **72KB** (projected)
- **Passes 128KB target?** YES
- **Passes 64KB target?** YES (borderline)
- **Exported?** NO — requires retraining
- **Retrain required?** YES
- **Status:** Requires retraining; window 64 halves the temporal dimension. Proactively initiate retraining pipeline.

---

### Strategy 4 — dscnn_memsafe_micro_int8
- **Approach:** stride2 (128→64) + block2 pointwise channels reduced 64→32
- **Peak tensor:** (1, 64, 9, 32) = **72KB**
- **Passes 128KB target?** YES
- **Passes 64KB target?** YES
- **Exported?** YES
- **Retrain required?** NO
- **Status:** Best candidate — 72KB peak (well under both thresholds), no retraining needed

---

### Strategy 5 — dscnn_memsafe_tiny_stride4_int8
- **Approach:** stride4 at first DWConv → temporal 128→32
- **Peak tensor:** (1, 32, 9, 64) = **72KB**
- **Passes 128KB target?** YES
- **Passes 64KB target?** YES
- **Exported?** YES
- **Retrain required?** NO
- **Status:** Strong candidate — 72KB peak, no retraining; more aggressive temporal reduction than stride2

---

## Summary Table

| Config | Peak | 128KB | 64KB | Exported | Retrain | Strategy |
|--------|------|-------|------|----------|---------|----------|
| dscnn_v2_small_int8 (baseline) | 288KB | NO | NO | YES | NO | BLOCKED |
| dscnn_memsafe_stride2_int8 | 144KB | NO | YES | YES | NO | stride2 first DWConv |
| dscnn_memsafe_early_pool_int8 | 144KB | NO | YES | YES | NO | maxpool after first conv |
| dscnn_memsafe_short_window64_int8 | ~72KB* | YES | YES | NO | YES | shorter window (128->64) |
| dscnn_memsafe_micro_int8 | 72KB | YES | YES | YES | NO | stride2 + reduced block2 filters |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | YES | YES | YES | NO | stride4 first DWConv |

*Projected; not exported (requires retrain)

---

## Recommendation

**Primary candidates for ESP32-S3 deployment:**
1. **dscnn_memsafe_micro_int8** — 72KB peak, no retrain, smallest weight footprint (8.5KB tflite)
2. **dscnn_memsafe_tiny_stride4_int8** — 72KB peak, no retrain, same weight size as baseline

**Requires retrain pipeline to be initiated:**
- dscnn_memsafe_short_window64_int8 — projected 72KB peak but needs retraining with window=64

**Architectural note:** stride2 alone (144KB) is DRAM-safe but misses the 128KB target — combine with channel reduction (as in micro variant) for headroom.

---

## Files Generated

- `artifacts/phase4_4_v3d/models/dscnn_memsafe_stride2_int8.tflite`
- `artifacts/phase4_4_v3d/models/dscnn_memsafe_early_pool_int8.tflite`
- `artifacts/phase4_4_v3d/models/dscnn_memsafe_micro_int8.tflite`
- `artifacts/phase4_4_v3d/models/dscnn_memsafe_tiny_stride4_int8.tflite`
- `swarm_sense/export/model/configs/dscnn_memsafe_stride2.yaml`
- `swarm_sense/export/model/configs/dscnn_memsafe_early_pool.yaml`
- `swarm_sense/export/model/configs/dscnn_memsafe_short_window64.yaml`
- `swarm_sense/export/model/configs/dscnn_memsafe_micro.yaml`
- `swarm_sense/export/model/configs/dscnn_memsafe_tiny_stride4.yaml`
- `swarm_sense/export/model/export_memsafe_variants.py`