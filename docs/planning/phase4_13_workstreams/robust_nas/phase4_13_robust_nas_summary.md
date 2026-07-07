# Phase 4.13: Robust NAS with LOSO Feedback Integration

**Date:** 2026-05-03
**Status:** COMPLETE
**Working Directory:** `/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/robust_nas/`

---

## 1. Why the Old NAS Objective Was Insufficient

### The Leak: Random-Split Val F1

The Phase 4.11 NAS objective maximized `val_macro_f1` on a **random split from training subjects**. This created a fundamental data leakage problem:

1. **Training-test contamination:** When val subjects overlap with training subjects, the model learns subject-specific patterns (sensor noise signatures, movement idiosyncrasies) that inflate val F1 but do not generalize.

2. **Val set class imbalance:** The val set (subject 109) contained only **9 of 12 activity classes**, causing checkpoint selection to overfit to the val subset.

3. **Massive val/test gaps observed in Phase 4.11:**
   - CNN1D_SMALL: val=0.9451, test=0.4097 (gap of 0.54)
   - nas_candidate_01: val=0.7458, test=0.2683 (gap of 0.48)
   - nas_candidate_04: val=0.9427, test=0.2634 (gap of 0.68)

4. **No candidate beat baseline:** All top-5 NAS candidates underperformed CNN1D_SMALL baseline (final_test_f1=0.4097) despite having high val F1 scores.

The old objective effectively selected models that overfit to training subject patterns rather than models that generalize across subjects.

---

## 2. Evolution of Robust NAS Objective

### Phase 4.11: Leak Detection
- **Objective:** Maximize val F1 on random split from training subjects
- **Problem:** Massive val/test gaps (0.48-0.68), no candidate beats baseline

### Phase 4.12: Zero-Shot Proxy + Variance Penalty
- **Objective:** zero_shot_score - 0.05 - memory_penalty
- **Problem:** Zero-shot proxy is not validated against actual cross-subject performance

### Phase 4.13: Actual LOSO Feedback Integration
- **Objective:** loso_mean_f1 - alpha * loso_std_f1 - memory_penalty
- **Improvement:** Uses actual Leave-One-Subject-Out validation to score candidates

---

## 3. New Robust NAS Objective (Phase 4.13)

### Formula

```
robust_score = loso_mean_f1 - alpha * loso_std_f1 - memory_penalty - latency_penalty
```

Where:
- **loso_mean_f1**: Mean F1 across Leave-One-Subject-Out (LOSO) folds (actual measured)
- **loso_std_f1**: Standard deviation of F1 across LOSO folds (cross-subject variance penalty)
- **alpha**: Variance penalty coefficient (default 0.5, tunable)
- **memory_penalty**: Candidates > 64KB peak memory get penalized 10% per 64KB over
- **latency_penalty**: Slow candidates get small additional penalty (5% max)

### Rationale

- **LOSO provides unbiased cross-subject estimate:** Leave-One-Subject-Out validation trains on N-1 subjects and tests on the held-out subject, giving an accurate picture of how the model generalizes to new subjects.
- **Penalizing variance:** A model with mean_f1=0.70 but std_f1=0.20 across subjects is less useful than one with mean_f1=0.65 and std_f1=0.05. The latter generalizes more reliably.
- **Memory constraint:** ESP32 has ~80KB arena limit. Candidates significantly exceeding this threshold are not board-feasible regardless of accuracy.
- **Fallback to proxy when LOSO unavailable:** When LOSO results are not yet available, uses zero-shot proxy with a conservative 0.05 variance penalty.

### Implementation

See `swarm_sense/search/robust_nas_scoring.py`:
- `load_loso_results()`: Load LOSO results from CSV file
- `compute_robust_score()`: Core scoring function using LOSO or fallback
- `rank_candidates_by_robustness()`: Ranks all candidates from CSV

---

## 4. LOSO Status

### LOSO Results Available: NO

The Phase 4.13 LOSO full validation was not yet available at time of this document generation.

- Phase 4.12 LOSO pilot: Only 2 models (CNN1D_SMALL, dscnn_memsafe_tiny_stride4) tested on 2 folds
- Full LOSO results (all subjects, all models): Expected from `full_loso` agent

### LOSO Expected Format

When LOSO results become available, they should have these columns:
```
candidate_id, mean_f1, std_f1, min_f1, max_f1, subject_worst_f1
```

### Current Shortlist (Proxy-Based)

Since LOSO results are not yet available, the robust shortlist uses zero-shot proxy scoring:

| Rank | Candidate | Family | Robust Score | Zero-Shot | Peak KB | Memory Penalty |
|------|-----------|--------|-------------|-----------|---------|----------------|
| 1 | nas_rank1 | CNN1D | 0.9491 | 0.9995 | 8.0 | 0.0000 |
| 2 | nas_rank2 | DSCNN | 0.9486 | 0.9992 | 8.0 | 0.0000 |
| 3 | nas_rank3 | CNN1D | 0.9485 | 0.9992 | 8.0 | 0.0000 |
| 4 | nas_rank4 | CNN1D | 0.9482 | 0.9990 | 16.0 | 0.0000 |
| 5 | nas_rank5 | CNN1D | 0.9481 | 0.9990 | 16.0 | 0.0000 |
| 6 | nas_rank6 | CNN1D | 0.9462 | 0.9979 | 32.0 | 0.0000 |
| 7 | nas_rank7 | CNN1D | 0.9450 | 0.9973 | 32.0 | 0.0000 |
| 8 | nas_rank8 | CNN1D | 0.9449 | 0.9972 | 32.0 | 0.0000 |
| 10 | nas_rank10 | CNN1D | 0.9446 | 0.9950 | 8.0 | 0.0000 |
| 9 | nas_rank9 | CNN1D | 0.9427 | 0.9960 | 32.0 | 0.0000 |

---

## 5. Candidates Worth Further Training

### Candidates with LOSO Validation: NONE YET

No LOSO validation results are available yet to make definitive recommendations.

### Proxy-Based Candidates for LOSO Evaluation

Based on Phase 4.12 proxy scoring, the following candidates should be prioritized for LOSO validation once available:

1. **nas_rank1 (CNN1D):** Top proxy score, 8KB peak, 3-block CNN with batchnorm
2. **nas_rank2 (DSCNN):** Depthwise separable may generalize better, 8KB peak
3. **nas_rank10 (CNN1D):** Low memory footprint (8KB), batchnorm, smallest zero-shot drop-off among top candidates

### When LOSO Results Become Available

When LOSO results are published to `docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv`, the robust_nas_scoring module will automatically:

1. Load LOSO results via `load_loso_results()`
2. Recompute robust scores using actual LOSO mean/std instead of proxy
3. Re-rank candidates by true robust_score

---

## 6. Board Test Recommendation

**Recommendation: WAIT - No LOSO validation available yet**

### Reasons

1. **No LOSO feedback:** Without actual LOSO validation, we cannot confirm any candidate generalizes across subjects.

2. **Baseline dominance observed in Phase 4.11:** CNN1D_SMALL baseline (test_f1=0.4097) beats all Phase 4.11 NAS candidates despite having higher parameter count.

3. **Zero-shot proxy failure:** The zero-shot scoring did not predict actual training performance in Phase 4.11.

4. **Phase 4.11 val/test gap was catastrophic:** Even with "correct" input shape [100, 27], all candidates showed 40-60% val/test gaps.

### When to Reconsider Board Testing

Board testing should be considered only when:
1. A candidate achieves LOSO mean_f1 > 0.45 AND loso_std_f1 < 0.15 (beating baseline with acceptable variance)
2. At least 3 independent LOSO runs confirm consistent performance
3. The robust_score incorporates actual LOSO feedback (not just proxy)

---

## 7. Cross-Subject Generalization: Why It Is Hard

### The Core Problem

PAMAP2 has 12 subjects with different physical characteristics:
- Different body compositions (height, weight, muscle mass)
- Different movement patterns (cadence, stride length, arm swing)
- Different sensor placement variations (tight/loose, orientation)

### Why NAS Fails at Cross-Subject Generalization

1. **Small dataset curse:** With only 9 training subjects, NAS search overfits to training subject patterns.

2. **High inter-subject variance:** Subject 101 and subject 109 may perform the same activity with very different sensor signatures.

3. **Architecture search space mismatch:** Most NAS search spaces are designed for image classification (ImageNet-style) where cross-subject variance is lower. Time-series HAR has unique challenges.

4. **Random split leakage:** Even when we do random subject splits, models learn subject-specific features that inflate validation metrics.

### What Might Help

1. **Data augmentation:** Time warping, noise injection, subject mixing (Mixup across subjects)
2. **Regularization:** Higher dropout, weight decay, stronger normalization
3. **Domain adaptation:** Adversarial training to learn subject-invariant features
4. **Simpler architectures:** Sometimes simpler models with fewer parameters generalize better

---

## 8. Pipeline for Ongoing Robust Candidate Selection

### Phase 4.13+ Workflow

```
1. Generate candidates (existing generate_candidates.py)
           |
2. Score with zero-shot proxy (existing zero_shot_proxy.py)
           |
3. Apply memory constraints (filter >80KB candidates)
           |
4. Score with robust_nas_scoring.py (Phase 4.13 updated)
           |          |
           |    [IF LOSO AVAILABLE]    [IF LOSO NOT AVAILABLE]
           |          |                        |
           v          v                        v
    loso_mean -     |              zero_shot - 0.05
    alpha*loso_std   |              - memory_penalty
    - memory_penalty |
           |          |                        |
           +-----------+                        |
                       v                        v
              Rank candidates by robust_score
                       |
           [IF robust_score > threshold]
                       |
                       v
           Submit for LOSO validation
                       |
           [IF LOSO results pass bar]
                       |
                       v
           Send for board testing
```

### Key Files

| File | Purpose |
|------|---------|
| `swarm_sense/search/robust_nas_scoring.py` | Robust scoring with LOSO integration |
| `docs/planning/phase4_13_workstreams/robust_nas/phase4_13_robust_shortlist.csv` | Re-ranked candidate shortlist |
| `docs/planning/phase4_13_workstreams/robust_nas/phase4_13_robust_nas_summary.md` | This document |

---

## 9. Flags

- **robust_scoring_with_loso**: IMPLEMENTED
- **loso_results_available**: NO
- **loso_integration**: PENDING (waiting for full_loso agent)
- **board_test_recommended**: NO
- **baseline_beaten**: NO (Phase 4.11 all candidates underperformed CNN1D_SMALL)
- **cross_subject_generalization_hard**: YES (documented in Section 7)

---

## 10. Next Steps

1. **Wait for full_loso agent:** Phase 4.13 LOSO full validation will generate `phase4_13_loso_results.csv`

2. **Re-run robust scoring:** When LOSO results are available, re-run:
   ```bash
   python -c "
   from swarm_sense.search.robust_nas_scoring import load_loso_results, rank_candidates_by_robustness
   loso = load_loso_results('docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv')
   ranked = rank_candidates_by_robustness('docs/planning/phase4_11_workstreams/nas_shape_fix/phase4_11_top50_candidates.csv', loso)
   print(f'Ranked {len(ranked)} candidates with LOSO feedback')
   "

3. **Update shortlist:** Regenerate `phase4_13_robust_shortlist.csv` with actual LOSO scores

4. **Make board test decision:** Based on true LOSO-based robust scores