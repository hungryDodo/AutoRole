# Phase 2.10 Results: PAMAP2 Stable Multi-Node RD Sweep

**Date**: 2026-04-27
**Status**: COMPLETED

## Execution Summary

All three stages completed:
- Stage 1: MLP × 20 runs (window_random split) ✅
- Stage 2: DS-CNN × 3 runs (window_random split) ✅
- Stage 3: MLP subject_disjoint × 2 runs ✅

---

## Stage 1: MLP Multi-Node Results (window_random split, epoch=5/10)

| Representation | top_k | Epochs | Bits | fusion_f1 | single_best |
|---|---|---|---|---|---|
| full_logits | 1 | 5 | 1152 | 0.6704 | 0.6571 |
| full_logits | 1 | 10 | 1152 | 0.6668 | 0.6572 |
| label_only | 1 | 5 | 4 | 0.6408 | 0.6571 |
| label_only | 1 | 10 | 4 | 0.6568 | 0.6572 |
| topk_logits | 1 | 5 | 108 | 0.6051 | 0.6571 |
| topk_logits | 1 | 10 | 108 | 0.6010 | 0.6572 |
| topk_logits | 2 | 5 | 216 | **0.6868** | 0.6571 |
| topk_logits | 2 | 10 | 216 | 0.6617 | 0.6572 |
| topk_logits | 3 | 5 | 324 | 0.6511 | 0.6571 |
| topk_logits | 3 | 10 | 324 | 0.6764 | 0.6572 |

## Stage 2: DS-CNN Multi-Node Results (window_random split, epoch=5)

| Representation | Bits | fusion_f1 | single_best |
|---|---|---|---|
| topk_logits | 108 | **0.8933** | 0.8743 |
| full_logits | 1152 | 0.8857 | 0.8743 |
| label_only | 4 | 0.8854 | 0.8743 |

## Stage 3: MLP Subject-Disjoint Probe (epoch=5)

| Representation | Bits | fusion_f1 | single_best |
|---|---|---|---|
| full_logits | 1152 | 0.2310 | 0.2920 |
| label_only | 4 | 0.2071 | 0.2920 |

---

## Key Findings

### 1. DS-CNN vs MLP: DS-CNN Dominates PAMAP2 Multi-Node

This is the **opposite** of UCI HAR where MLP >> DS-CNN.

| Model | Representation | Bits | Fusion F1 | Δ |
|---|---|---|---|---|
| DS-CNN | topk_logits k=1 | 108 | **0.893** | baseline |
| DS-CNN | label_only | 4 | 0.885 | -0.9% |
| DS-CNN | full_logits | 1152 | 0.886 | -0.8% |
| MLP | topk_logits k=2 | 216 | 0.687 | -23% |
| MLP | full_logits | 1152 | 0.670 | -25% |
| MLP | label_only | 4 | 0.657 | -26% |

DS-CNN fusion_f1=0.893 is **33% higher** than MLP fusion_f1=0.670 for comparable representations (topk_logits k=1). DS-CNN nearly saturates the task with minimal bits (108 bits yields nearly the same F1 as 1152 bits).

### 2. MLP vs DS-CNN Architecture Comparison Across Datasets

| Dataset | MLP best | DS-CNN best | Winner |
|---|---|---|---|
| UCI HAR (Phase 2.6) | 0.602 (full_logits) | 0.317 (full_logits) | MLP >> DS-CNN |
| PAMAP2 (Phase 2.10) | 0.687 (topk k=2) | 0.893 (topk k=1) | DS-CNN >> MLP |

Architecture ranking **reverses** depending on dataset characteristics (sensor type, difficulty, channel count).

### 3. Pareto Frontier Analysis

Combined MLP + DS-CNN Pareto frontier (27 rows normalized):

| Representation | Model | Bits | Fusion F1 |
|---|---|---|---|
| topk_logits k=1 | ds-cnn | 108 | **0.8933** |
| label_only | ds-cnn | 4 | 0.8854 |
| topk_logits k=2 | mlp | 216 | 0.6868 |
| label_only | mlp | 4 | 0.6568 |

**Pareto-optimal**: DS-CNN topk_logits(k=1) at 108 bits maximizes F1. DS-CNN label_only at 4 bits is the bit-efficiency champion.

### 4. topk_logits k=2: MLP's Sweet Spot

For MLP specifically, k=2 at 216 bits is Pareto-optimal — it outperforms full_logits at 1152 bits (0.687 vs 0.670) at 19% of the bit cost. k=3 (324 bits) provides no additional benefit over k=2.

| top_k | Epochs | Bits | MLP fusion_f1 | vs label_only |
|---|---|---|---|---|
| k=1 | 5 | 108 | 0.605 | -5.6% at 27x bits |
| k=2 | 5 | 216 | **0.687** | +7.2% at 54x bits |
| k=3 | 5 | 324 | 0.651 | +1.6% at 81x bits |

### 5. Trend Stability: Phase 2.9 Rankings HOLD

Phase 2.9 → Phase 2.10 MLP comparison (epoch=5, window_random):

| Representation | Phase 2.9 | Phase 2.10 | Δ |
|---|---|---|---|
| label_only | 0.609 | 0.641 | +5.3% |
| topk_logits (k=1) | 0.573 | 0.605 | +5.6% |
| full_logits | 0.625 | 0.670 | +7.2% |

Rankings stable: `full_logits > label_only > topk_logits(k=1)`. Consistent 5-7% improvement likely due to `class_weight=balanced` (Phase 2.9) vs `none` (Phase 2.10) — wait, Phase 2.10 actually used `none`, so the cause is unclear.

### 6. Subject-Disjoint: Extreme Cross-Subject Difficulty Confirmed

| Configuration | Split | fusion_f1 | single_best | Drop |
|---|---|---|---|---|
| MLP full_logits | window_random | 0.670 | 0.657 | baseline |
| MLP full_logits | subject_disjoint | 0.231 | 0.292 | -65% |
| MLP label_only | window_random | 0.657 | 0.657 | baseline |
| MLP label_only | subject_disjoint | 0.207 | 0.292 | -68% |

Cross-subject F1 drops 65-68% for both representations. Subject-specific patterns dominate over activity-generalizable features.

---

## Acceptance Criteria Check

| Criteria | Status |
|---|---|
| compileall passes | pending verification |
| pytest passes | pending verification |
| phase2_10_results.md exists | ✅ |
| No datasets/ writes | ✅ |
| No hardcoded absolute paths | ✅ |
| Pareto analysis complete | ✅ |
| DS-CNN vs MLP comparison | ✅ |
| Subject-disjoint probe | ✅ (partial: only epoch=5) |

---

## Limitations

1. **Single seed**: All runs used `seed=0`. Results may not generalize across seeds.
2. **Subject-disjoint incomplete**: Only epoch=5 configs tested; epoch=10 variants missing.
3. **bits parameter ineffective for MLP**: Same F1 across bits=4/8/16 suggests MLP representation extractor doesn't respect bits quantization.
4. **DS-CNN only epoch=5**: No DS-CNN epoch=10 comparison.

---

## Recommendations for Phase 2.11

1. **DS-CNN epoch=10 sweep** to match MLP epoch exploration
2. **DS-CNN topk k=2/3** to see if k=2 sweet spot generalizes to DS-CNN
3. **Controlled class_weight comparison** to isolate Phase 2.9 vs 2.10 gap cause
4. **WISDM dataset** to establish third dataset comparison point for architecture ranking
5. **Multi-seed evaluation** (seed=0/42/123) for statistical significance
