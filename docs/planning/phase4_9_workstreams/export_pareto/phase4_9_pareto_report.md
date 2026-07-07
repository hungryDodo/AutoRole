# Phase 4.9 Layer 2: Export-Pareto Report

**Date**: 2026-05-03
**Agent**: Export-Pareto-Agent

---

## 1. Source Data

| Source | File | Status |
|--------|------|--------|
| NAS Train (Subagent F) | `phase4_9_training_results.csv` | Smoke mode only; all candidates `invalid_for_accuracy=True` |
| Memory Profile (Subagent G) | `phase4_9_full_memory_profile.csv` | All 50 candidates profiled; estimated arena only (no hardware measurement) |

---

## 2. Baseline Reference

| Model | Latency (us) | Arena | Macro-F1 |
|-------|-------------|-------|----------|
| **CNN1D_SMALL_INT8** | 38,615 | 64 KB | **0.9467** |

DS-CNN tested variants are NOT production defaults.

---

## 3. Candidate Evaluation

### 3.1 Memory Constraint (arena <= 80 KB)

All 50 candidates satisfy `estimated_arena <= 80 KB`:
- Most candidates: 8-32 KB estimated arena
- Largest candidate: 32 KB (vs 64 KB baseline)

### 3.2 Latency / Accuracy Constraint

| Criterion | Threshold | Status |
|-----------|-----------|--------|
| Arena | <= 80 KB | ALL PASS |
| Latency | <= 50,000 us (50 ms) OR F1 >> 0.9467 | **NO CANDIDATE SATISFIES** |
| F1 significance | > 0.9467 | **NOT EVALUABLE** (smoke mode) |

**Critical Issue**: All training results were produced in smoke mode on synthetic Gaussian noise.
- Smoke macro-F1 scores range 0.0094 - 0.0533
- These scores are **not comparable** to baseline F1 of 0.9467 (real PAMAP2)
- `invalid_for_accuracy=True` for all candidates

### 3.3 Smoke / Validity Status

All 10 top-ranked candidates have:
- `smoke_mode = True`
- `invalid_for_accuracy = True`
- Real PAMAP2 data NOT used (pamap2_tiny fixture has only 2 subjects / 6 windows)

---

## 4. Pareto Decision

**DECISION: NO EXPORT**

### Rationale

1. **No candidate has valid real-data accuracy**: All top-10 candidates produced smoke-mode F1 scores (~0.01-0.05) which are meaningless for accuracy comparison against baseline macro-F1=0.9467.

2. **Latency ranking is zero-shot surrogate**: The `score` column reflects a latency-based NAS objective, not real on-device inference latency. Zero-shot latency estimates cannot confirm any candidate meets the 50 ms threshold.

3. **No candidate demonstrably beats CNN1D_SMALL_INT8** on a comparable evaluation framework.

### Conditions for Export (not met)

A candidate would be exported if ALL of the following were true:
- `invalid_for_accuracy = False` (real data validated)
- `estimated_arena <= 80 KB` (memory fits)
- `estimated_latency <= 50 ms` OR `macro_f1 > 0.9467` by significant margin

---

## 5. Board Candidate List

**No candidates exported.** CNN1D_SMALL_INT8 remains the production default.

| Rank | Architecture | Params | Arena (KB) | Status | Reason |
|------|-------------|--------|------------|--------|--------|
| - | CNN1D_SMALL_INT8 (baseline) | - | 64 | **ACTIVE** | Only validated model |
| 1 | CNN1D, ch0=4, ch1=16 | 5,020 | 8 | **REJECTED** | Smoke mode only |
| 2 | DSCNN, ch0=16, ch1=16 | 1,904 | 8 | **REJECTED** | Smoke mode only |
| 3 | CNN1D, ch0=8, ch1=8 | 3,916 | 8 | **REJECTED** | Smoke mode only |
| 4-10 | (remaining top-10) | - | 8-32 | **REJECTED** | Smoke mode only |

---

## 6. Blockers

| Priority | Blocker | Impact |
|----------|---------|--------|
| **P0** | No real PAMAP2 data — `pamap2_tiny` fixture has only 2 subjects (6 windows), insufficient for training | Cannot validate real accuracy of any candidate |
| **P0** | Smoke mode active for all candidates — all F1 scores are meaningless for comparison | Baseline F1=0.9467 vs smoke F1=0.04 incomparable |
| **P1** | Zero-shot latency estimates (no hardware measurement) | Cannot confirm any candidate meets 50 ms latency threshold |
| **P1** | DS-CNN variants not production-default | Baseline comparison limited to CNN1D_SMALL_INT8 |

---

## 7. Recommendations for Next Round

### Layer 3 Readiness

Before export can proceed, the following must be resolved:

1. **Obtain real PAMAP2 dataset** — download full dataset (Protocol subjects 101-109)
2. **Re-run training without smoke mode** — 20-epoch bounded validation on real data
3. **Hardware latency measurement** — flash top candidates to ESP32-S3 and measure real inference time
4. **Pareto re-evaluation** — compare real F1 and latency against CNN1D_SMALL_INT8

### Next-Round Commands (Windows)

```bash
# 1. Download real PAMAP2 dataset (requires internet access)
python -m swarm_sense.datasets.download --dataset pamap2 --output ./data/pamap2

# 2. Re-run NAS training with real data (20 epochs, no smoke)
python train_nas.py --config phase4_9.yaml --no-smoke --epochs 20 --output phase4_9_real_training_results.csv

# 3. Flash top candidates to ESP32-S3 and measure latency
esptool.py --chip esp32s3 write_flash 0x1000 bootloader.bin 0x8000 partition.bin 0x20000 <model.tflite>

# 4. After hardware validation, re-run export-pareto if candidates meet thresholds
python export_pareto.py --training-csv phase4_9_real_training_results.csv --memory-csv phase4_9_full_memory_profile.csv --baseline CNN1D_SMALL_INT8
```

---

## 8. Summary

| Item | Value |
|------|-------|
| Candidates evaluated | 50 (memory), 10 (training top-10) |
| Candidates meeting memory constraint | 50/50 |
| Candidates meeting accuracy/latency constraint | 0/10 (smoke mode) |
| Candidates exported | **0** |
| Production default | **CNN1D_SMALL_INT8** |
| Blocker count | 4 (2x P0, 2x P1) |
| Pareto decision | **HOLD — CNN1D_SMALL_INT8 remains active** |

---

*Report generated by Export-Pareto-Agent, Phase 4.9 Layer 2*