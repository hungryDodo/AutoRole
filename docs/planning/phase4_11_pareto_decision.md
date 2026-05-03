# Phase 4.11 Pareto Decision

**Generated**: 2026-05-03
**Phase**: 4.11 (Final Analysis)

---

## Q1: Does CNN1D_SMALL remain production default?

**YES — CNN1D_SMALL remains the production default.**

**Evidence**:
| Metric | CNN1D_SMALL | dscnn_tiny_stride4 | Best NAS (nas_candidate_02) |
|--------|-------------|---------------------|----------------------------|
| Test F1 (subject 108) | **0.4097** | 0.3679 | 0.3679 |
| Latency | **38,615 us** | 85,904 us | N/A (not board-proven) |
| Memory | **64KB** | 64KB | 64KB |
| Pareto optimal | **YES** | YES (secondary) | NO |

**CNN1D_SMALL dominates all alternatives on the cross-subject metric that matters for production.**

---

## Q2: Are any NAS candidates ready for board testing?

**NO — no NAS candidate is ready for board testing.**

**Reason**: All top-5 NAS candidates tested (nas_candidate_01 through nas_candidate_05) score 0.035-0.060 below the CNN1D_SMALL baseline on true cross-subject F1 (subject 108 held out). Beating the baseline is the minimum bar for board testing candidacy.

**NAS results**:
| Candidate | Test F1 (subject 108) | vs CNN1D_SMALL | Board-Ready? |
|-----------|----------------------|----------------|---------------|
| CNN1D_SMALL baseline | 0.4097 | — | YES |
| nas_candidate_02 (DSCNN) | 0.3679 | -0.0418 | NO |
| nas_candidate_03 (CNN1D) | 0.3600 | -0.0497 | NO |
| nas_candidate_04 (DSCNN) | 0.3579 | -0.0518 | NO |
| nas_candidate_05 (DSCNN) | 0.3499 | -0.0598 | NO |
| nas_candidate_01 (DSCNN) | 0.3499 | -0.0598 | NO |

**To qualify for board testing, an NAS candidate must:**
1. Beat CNN1D_SMALL baseline (0.4097) on subject-disjoint test F1
2. Fit in 64KB arena
3. Have board-characterized latency

None of the current top-5 candidates meet criterion 1.

---

## Q3: What's the updated Pareto frontier order?

**Pareto frontier (memory-constrained at 64KB arena)**:

| Rank | Candidate | Latency (us) | Test F1 (subj 108) | Notes |
|------|-----------|--------------|-------------------|-------|
| 1 | CNN1D_SMALL | 38,615 | 0.4097 | PRODUCTION DEFAULT |
| 2 | dscnn_tiny_stride4 | 85,904 | 0.3679 | SECONDARY (2.2x slower, lower F1) |

**Interpretation**:
- CNN1D_SMALL is the only member of the efficient frontier (best latency AND best accuracy)
- dscnn_tiny_stride4 is technically Pareto-optimal (no candidate dominates it on both latency and accuracy simultaneously) but it offers no advantage: it is 2.2x slower AND has lower accuracy than CNN1D_SMALL
- The Pareto frontier is effectively a single point: CNN1D_SMALL
- 14 out of 50 NAS candidates fit in 64KB; none beat CNN1D_SMALL

**Dropped from frontier** (no longer considered):
- CNN1D_TINY: dominated by CNN1D_SMALL (same latency, higher F1)
- dscnn_memsafe_micro: dominated by CNN1D_SMALL (2.6x slower, lower F1)
- All NAS candidates: dominated by CNN1D_SMALL (lower F1, no latency advantage)

---

## Q4: What needs to happen before new board test candidates can be validated?

### Immediate (required before any new board test candidate)

1. **Fix validation split to be subject-disjoint**
   - Root cause: `window_random` split leaks training subject data into validation
   - Effect: Val F1 scores are 2.5x higher than true cross-subject F1 (0.94 vs 0.40)
   - Fix: All training runs must use `split_mode=subject_disjoint` (train: N-1 subjects, test: held-out)
   - This applies to baseline candidates AND NAS candidates

2. **Re-run baseline with subject-disjoint split to establish new ground truth**
   - Current ground truth (CNN1D_SMALL test F1 on subject 108) = 0.4097 (10 epochs, seed 1)
   - Run 3-seed evaluation to establish confidence interval on cross-subject F1

### Before NAS candidate qualifies for board testing

3. **NAS search must optimize for cross-subject F1, not random-split val F1**
   - Current val F1 (random split) is inflated by ~2.5x
   - Optimizing for random-split val F1 produces candidates that overfit to in-subject patterns
   - Subject-disjoint test F1 (held-out subject) is the correct proxy for production performance

4. **NAS candidate must beat 0.4097 on subject-disjoint test F1**
   - This is the minimum bar for production candidacy
   - Candidates that beat CNN1D_SMALL on cross-subject F1 are ready for board characterization

### Before dscnn_tiny_stride4 can be re-evaluated

5. **Re-run accuracy measurement with subject-disjoint split**
   - Phase 4.8 DS-CNN accuracy (0.9446 mean) was measured on `window_random` split
   - True cross-subject F1 may differ significantly
   - If dscnn_tiny_stride4 beats 0.4097 on subject-disjoint split, re-evaluate as board candidate

---

## Summary

| Decision | Outcome |
|----------|---------|
| Production default | CNN1D_SMALL (confirmed) |
| New board-test candidates | NONE — all NAS candidates underperform baseline |
| Pareto frontier | CNN1D_SMALL (sole efficient point), dscnn_tiny_stride4 (secondary, dominated on accuracy) |
| Key blocker | Domain shift from non-subject-disjoint validation split — NOT resolved in training |
| Path forward | Subject-disjoint validation sweep + re-optimize NAS for cross-subject F1 |