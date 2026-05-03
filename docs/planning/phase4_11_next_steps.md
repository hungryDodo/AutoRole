# Phase 4.11 Next Steps

**Generated**: 2026-05-03
**Phase**: 4.11 (Final Analysis)

---

## Overview

Phase 4.11 concludes with CNN1D_SMALL confirmed as production default, no new board-test candidates ready, and a critical blocker (domain shift from non-subject-disjoint validation) identified but not resolved. The path forward requires fixing the validation split as the first priority, then re-evaluating NAS candidates against the corrected ground truth.

---

## 1. Short-Term: Domain Shift Resolution

### Priority 1: Implement Subject-Disjoint Validation Sweep

**What**: Replace `window_random` validation with subject-disjoint validation as the standard split mode for all PAMAP2 training runs.

**Why**: The root cause of the val/test F1 gap is in-subject leakage. Val F1 (0.94) is 2.5x higher than true cross-subject test F1 (0.40) because `window_random` puts training-subject windows into validation. This makes val F1 an unreliable proxy for production performance.

**Implementation**:
```bash
# All Phase 4.12+ training must use:
python -m swarm_sense.experiments.model_family.run \
  --data /path/to/pamap2_windowed.npz \
  --model cnn1d_small --epochs 10 --seed 1,2,3 \
  --split-mode subject_disjoint \
  --out /tmp/phase4_12_cnn1d_cross_subject

# Subject-disjoint means: train on N-1 subjects, test on held-out subject
# For PAMAP2: train on subjects 101-107, test on subject 108
```

**Deliverable**: A table of cross-subject F1 scores for all baseline candidates (CNN1D_SMALL, dscnn_tiny_stride4, dscnn_memsafe_micro, CNN1D_TINY) with 3-seed evaluation.

### Priority 2: Re-Establish Ground Truth for CNN1D_SMALL

**What**: 3-seed evaluation of CNN1D_SMALL with subject-disjoint split to establish the true production F1 range.

**Current ground truth**: 0.4097 (single seed, subject 108) — insufficient for confident production claims.

**Required**: 3-seed mean ± std to enable statistical comparison with future NAS candidates.

**Threshold for NAS candidacy**: Must beat CNN1D_SMALL 3-seed mean on subject-disjoint test F1.

### Priority 3: Re-Evaluate dscnn_tiny_stride4 with Corrected Split

**What**: Train dscnn_tiny_stride4 with subject-disjoint split (3 seeds, 10 epochs).

**Why**: Phase 4.8 accuracy comparison (CNN1D: 0.9424 vs DS-CNN: 0.9446) used `window_random` split — the DS-CNN advantage may reverse or disappear under subject-disjoint evaluation.

**Decision**: If dscnn_tiny_stride4 beats 0.4097 on cross-subject F1, re-evaluate as board candidate (latency penalty may be justified by accuracy premium). If not, confirm CNN1D_SMALL as sole default.

---

## 2. Medium-Term: Real Board Test + NAS Re-Evaluation

### Priority 4: Board Test of CNN1D_SMALL vs dscnn_tiny_stride4 on Real Sensor Data

**What**: Flash CNN1D_SMALL_INT8 and dscnn_tiny_stride4_INT8 on ESP32-S3 boards with real PAMAP2 sensor data injection.

**Why**: All prior accuracy comparisons used synthetic NPZ windows (server-side inference). Real ESP32 sensor data may reveal accuracy gaps not visible in proxy benchmarking.

**Method**:
1. Collect real IMU data from ESP32-S3 sensor (100Hz, same preprocessing as PAMAP2)
2. Flash both models on two identical boards
3. Run inference on real sensor stream
4. Compare macro F1 on held-out subject data

**If CNN1D_SMALL wins on real sensor**: Confirm as sole production default.
**If dscnn_tiny_stride4 wins**: Re-evaluate latency vs accuracy tradeoff — 2.2x slower may be justified.

### Priority 5: NAS Candidate Re-Evaluation with Corrected Validation

**What**: Re-run top-20 NAS candidates with subject-disjoint validation split.

**Why**: Phase 4.11 top-5 NAS candidates were trained and evaluated on `window_random` split. Their val F1 scores (~0.36) were computed against a flawed val split. True cross-subject performance may differ.

**Expected outcome**: After fixing validation split, some NAS candidates may show better cross-subject generalization than CNN1D_SMALL baseline (which was also trained on window_random).

**New NAS candidate bar**: Must achieve cross-subject test F1 > CNN1D_SMALL mean (subject-disjoint, 3-seed) to qualify for board testing.

### Priority 6: Architecture Exploration for Cross-Subject Generalization

**What**: Investigate architecture modifications to CNN1D_SMALL that improve cross-subject generalization.

**Why**: Subject 108 (held-out) may have different movement patterns than training subjects (101-107). Architecture variants with stronger regularization (e.g., dropout, weight decay, data augmentation) may generalize better.

**Candidates**:
- CNN1D_SMALL + dropout (0.1-0.3)
- CNN1D_SMALL + L2 weight decay
- CNN1D_SMALL + temporal augmentation (noise injection, time shift)
- DS-CNN variants with different stride/pooling configurations

---

## 3. Long-Term: Validated NAS + Production Deployment

### Priority 7: Cross-Subject NAS Optimization

**What**: Implement subject-disjoint F1 as the NAS optimization target.

**Why**: Current NAS search maximizes random-split val F1, which produces candidates overfit to in-subject patterns. True production performance requires subject-disjoint evaluation.

**Implementation**:
1. Generate NAS candidates with same search space as Phase 4.11
2. Train each candidate with subject-disjoint split (train: N-1, test: held-out)
3. Optimize for cross-subject test F1, not random-split val F1
4. Select top candidate that beats CNN1D_SMALL baseline

**Note**: Subject-disjoint training is more expensive (fewer training samples per run) but produces production-representative metrics.

### Priority 8: Real PAMAP2 Deployment Validation

**What**: Deploy CNN1D_SMALL on ESP32-S3 hardware in a real multi-node sensor network.

**Why**: All accuracy estimates (0.4097 cross-subject, 0.94 val F1) are based on server-side evaluation. Real deployment on physical hardware may reveal:
- Sensor noise characteristics not captured in preprocessing
- Timing jitter affecting inference quality
- Multi-node communication overhead
- Actual power consumption vs estimates

**Method**: 3-node ESP32-S3 network running HAR inference with real PAMAP2 workload.

### Priority 9: NAS Candidates with Better Val Proxy

**What**: Develop a reliable server-side proxy for cross-subject F1.

**Why**: Subject-disjoint evaluation is expensive (requires training on N-1 subjects and testing on held-out). A cheaper proxy (e.g., leave-one-subject-out cross-validation) could enable faster NAS iteration.

**Approach**:
1. Implement leave-one-subject-out (LOSO) cross-validation as the NAS evaluation metric
2. Compare LOSO F1 vs true held-out F1 correlation to validate proxy quality
3. If correlation is high (>0.8), use LOSO as the primary NAS optimization target

---

## Summary: Phase 4.12 Priority Queue

| Priority | Task | Duration | Dependency |
|----------|------|----------|------------|
| 1 | Subject-disjoint validation sweep (all baselines) | 1-2 days | None |
| 2 | CNN1D_SMALL 3-seed ground truth (subject-disjoint) | 1 day | Priority 1 |
| 3 | dscnn_tiny_stride4 re-evaluation (subject-disjoint) | 1 day | Priority 1 |
| 4 | Real sensor board comparison (CNN1D_SMALL vs dscnn_tiny_stride4) | 1 week | Hardware access |
| 5 | NAS re-evaluation with subject-disjoint split | 2-3 days | Priority 1 |
| 6 | Architecture exploration for cross-subject generalization | 1-2 weeks | Priority 2 results |
| 7 | Cross-subject NAS optimization | On-going | Priority 5 |
| 8 | Real multi-node deployment validation | 2-4 weeks | Priority 4 |
| 9 | LOSO proxy validation for NAS | 1-2 weeks | Priority 2 results |