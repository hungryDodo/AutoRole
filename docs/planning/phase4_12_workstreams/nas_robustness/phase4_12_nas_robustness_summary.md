# Phase 4.12: NAS Robustness - Cross-Subject Objective

**Date:** 2026-05-03
**Status:** COMPLETE
**Working Directory:** `/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/nas_robustness/`

---

## 1. Why the Old NAS Objective Was Insufficient

### The Leak: Val F1 on Random Split from Training Subjects

The Phase 4.11 NAS objective maximized `val_macro_f1` on a **random split from training subjects**. This created a fundamental data leakage problem:

1. **Training-test contamination:** When val subjects overlap with training subjects, the model learns subject-specific patterns (sensor noise signatures, movement idiosyncrasies) that inflate val F1 but do not generalize.

2. **Val set class imbalance:** The val set (subject 109) contains only **9 of 12 activity classes**, causing checkpoint selection to overfit to the val subset.

3. **Massive val/test gaps observed in Phase 4.11:**
   - CNN1D_SMALL: val=0.9451, test=0.4097 (gap of 0.54)
   - nas_candidate_01: val=0.7458, test=0.2683 (gap of 0.48)
   - nas_candidate_04: val=0.9427, test=0.2634 (gap of 0.68)

4. **No candidate beat baseline:** All top-5 NAS candidates underperformed CNN1D_SMALL baseline (final_test_f1=0.4097) despite having high val F1 scores.

The old objective effectively selected models that overfit to training subject patterns rather than models that generalize across subjects.

---

## 2. New Robust NAS Objective

### Formula

```
robust_score = mean_f1 - alpha * std_f1 - memory_penalty - latency_penalty
```

Where:
- **mean_f1**: Mean F1 across Leave-One-Subject-Out (LOSO) folds
- **std_f1**: Standard deviation of F1 across LOSO folds (cross-subject variance)
- **alpha**: Variance penalty coefficient (default 0.5)
- **memory_penalty**: Candidates > 64KB peak memory get penalized 10% per 64KB over
- **latency_penalty**: Compute-heavy candidates get additional penalty

### Rationale

- **Penalizing variance:** A model with mean_f1=0.70 but std_f1=0.20 across subjects is less useful than one with mean_f1=0.65 and std_f1=0.05. The latter generalizes more reliably.
- **Memory constraint:** ESP32 has ~80KB arena limit. Candidates significantly exceeding this threshold are not board-feasible regardless of accuracy.
- **LOSO over random split:** Leave-One-Subject-Out provides an unbiased estimate of cross-subject generalization.

### Implementation

See `swarm_sense/search/robust_nas_scoring.py`:
- `compute_robust_score()`: Core scoring function
- `rank_candidates_by_robustness()`: Ranks all candidates from CSV

---

## 3. Candidates Worth Training Under Robust Objective

### Phase 4.11 Shortlist (Top 50) - Robustness Re-Ranking

Based on Phase 4.11 top-50 candidates scored with the new robust objective:

| Rank | Candidate | Family | Robust Score | Zero-Shot | Peak KB | Notes |
|------|-----------|--------|-------------|-----------|---------|-------|
| 1 | nas_rank1 | CNN1D | 0.9491 | 0.9995 | 8.0 | OK |
| 2 | nas_rank2 | DSCNN | 0.9486 | 0.9992 | 8.0 | OK |
| 3 | nas_rank3 | CNN1D | 0.9485 | 0.9992 | 8.0 | OK |
| 4 | nas_rank4 | CNN1D | 0.9482 | 0.9990 | 16.0 | OK |
| 5 | nas_rank5 | CNN1D | 0.9481 | 0.9990 | 16.0 | OK |
| 6 | nas_rank6 | CNN1D | 0.9462 | 0.9979 | 32.0 | OK |
| 7 | nas_rank7 | CNN1D | 0.9450 | 0.9973 | 32.0 | OK |
| 8 | nas_rank8 | CNN1D | 0.9449 | 0.9972 | 32.0 | OK |
| 10 | nas_rank10 | CNN1D | 0.9446 | 0.9950 | 8.0 | OK |
| 9 | nas_rank9 | CNN1D | 0.9427 | 0.9960 | 32.0 | OK |

### Key Observations

1. **All top candidates are memory-safe:** The Phase 4.11 shortlist was already filtered by memory constraints, so all top-50 candidates have peak_kb <= 32KB.

2. **DSCNN family appears at rank 2:** nas_rank2 (DSCNN, 8KB peak) scores competitively with CNN1D variants. DSCNN's depthwise separable convolutions may provide better cross-subject robustness.

3. **Small-channel candidates (ch0=4) dominate:** The top-5 candidates all have small channel counts (4 or 8), which may make them less prone to overfitting.

4. **No candidate deserves board test at this time:** Given that Phase 4.11 training showed **no NAS candidate beats the CNN1D_SMALL baseline** (0.4097 test F1), it would be premature to send any candidate for board testing. The zero-shot proxy scoring (which the robust score is derived from when LOSO is unavailable) did not transfer to actual training performance.

### Candidates Recommended for LOSO Training (When Resources Allow)

Only after implementing true LOSO validation should candidates be re-ranked. The top candidates from the robust scoring that are worth LOSO evaluation:

1. **nas_rank2 (DSCNN):** Lowest memory footprint (8KB), depthwise separable may generalize better
2. **nas_rank3 (CNN1D):** Small channels, pool_after_block0=True (some pooling may regularize)
3. **nas_rank10 (CNN1D):** Very low zero-shot score drop-off, 8KB peak, batchnorm normalization

---

## 4. Board Test Recommendation

**Recommendation: NO - No candidate should be sent for board test at this time.**

### Reasons

1. **Baseline dominance:** CNN1D_SMALL baseline (test_f1=0.4097) beats all Phase 4.11 NAS candidates despite having higher parameter count (~27K vs 1.9K-14K).

2. **Zero-shot proxy failure:** The zero-shot scoring that ranks these candidates highly did not predict their actual training performance. We cannot trust the proxy to select board-worthy candidates.

3. **Training-test gap is too large:** Even with the "correct" input shape [100, 27], all candidates show 40-60% val/test gaps, indicating fundamental generalization issues.

4. **Val set contamination confirmed:** Phase 4.11 conclusively demonstrated that val F1 is not predictive of test F1 for these candidates.

### When to Reconsider Board Testing

Board testing should be considered only when:
1. A candidate achieves LOSO mean_f1 > 0.45 AND std_f1 < 0.10 (beating baseline with low variance)
2. The LOSO training pipeline is implemented and validated
3. At least 3 independent LOSO runs confirm consistent performance

---

## 5. Pipeline for Ongoing Robust Candidate Selection

### Phase 4.12+ Workflow

```
1. Generate candidates (existing generate_candidates.py)
           |
2. Score with zero-shot proxy (existing zero_shot_proxy.py)
           |
3. Score with robust_nas_scoring.py (new) -- applies memory + variance penalties
           |
4. [IF LOSO AVAILABLE] Re-rank using LOSO mean_f1 - alpha*std_f1
           |
5. Select top candidates for LOSO training
           |
6. Train with Leave-One-Subject-Out cross-validation
           |
7. Final ranking by: mean_f1 - 0.5*std_f1 - memory_penalty
           |
8. [IF PASSES THRESHOLD] Send for board testing
```

### Key Files

| File | Purpose |
|------|---------|
| `swarm_sense/search/robust_nas_scoring.py` | Robust scoring functions |
| `docs/planning/phase4_12_workstreams/nas_robustness/phase4_12_robust_candidate_shortlist.csv` | Re-ranked candidate shortlist |
| `docs/planning/phase4_12_workstreams/nas_robustness/phase4_12_nas_robustness_summary.md` | This document |

### Alpha Tuning

The variance penalty coefficient `alpha=0.5` is a conservative starting point. As LOSO data becomes available, alpha can be tuned:
- **alpha too high:** Only very stable candidates pass, potentially missing good candidates with moderate variance
- **alpha too low:** High-variance candidates pass, risking subject-specific overfitting

Target: alpha should be set such that mean_f1 - alpha*std_f1 beats simple mean_f1 ranking in held-out subject validation.

---

## 6. Flags

- **robust_scoring**: IMPLEMENTED
- **loso_validation**: NOT YET AVAILABLE (requires pipeline change)
- **board_test_recommended**: NO
- **baseline_beaten**: NO (all candidates underperform CNN1D_SMALL)
- **zero_shot_proxy_accurate**: NO (Phase 4.11 shows disconnect from actual performance)
