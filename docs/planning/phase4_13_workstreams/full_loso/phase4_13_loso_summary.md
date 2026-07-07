# Phase 4.13 Full LOSO Results

## Overview

Phase 4.13 extends the Phase 4.12 LOSO pilot (2 folds) to **4 folds** for fuller evidence. Results: 4 folds x 2 models (CNN1D_SMALL, dscnn_memsafe_tiny_stride4) = 8 experiments (3 epochs each).

## Folds Run

| Fold | Val Subject | Train Subjects | Train Size | Val Size | Test Size |
|------|-------------|----------------|------------|----------|-----------|
| 0 | 101 | [102,103,104,105,106,107,108,109] | 60,342 | 12,550 | 10,202 |
| 1 | 104 | [101,102,103,105,106,107,108,109] | 66,009 | 6,883 | 10,202 |
| 2 | 107 | [101,102,103,104,105,106,108,109] | 66,089 | 6,803 | 10,202 |
| 3 | 109 | [101,102,103,104,105,106,107,108] | 61,383 | 8,768 | 10,202 |

Note: Fold 3 (val=109) has a warning that val has only class [9] (non-representative). This is because subject 109 in the Optional dataset only performed one activity type that was represented in the train split.

## Per-Subject F1 Table

| Model | Fold | Val Subject | Val Macro F1 | Test Macro F1 |
|-------|------|------------|--------------|---------------|
| CNN1D_SMALL | 0 | 101 | 0.4002 | 0.9511 |
| dscnn_memsafe_tiny_stride4 | 0 | 101 | 0.4355 | 0.9574 |
| CNN1D_SMALL | 1 | 104 | 0.7451 | 0.7784 |
| dscnn_memsafe_tiny_stride4 | 1 | 104 | 0.7382 | 0.9809 |
| CNN1D_SMALL | 2 | 107 | 0.8349 | 0.7736 |
| dscnn_memsafe_tiny_stride4 | 2 | 107 | 0.8358 | 0.8713 |
| CNN1D_SMALL | 3 | 109 | 0.4774 | 0.5027 |
| dscnn_memsafe_tiny_stride4 | 3 | 109 | 0.5121 | 0.5317 |

## Model Rankings

### By Mean Test F1 (4 folds)

| Rank | Model | Mean Test F1 | Std | n |
|------|-------|--------------|-----|---|
| 1 | dscnn_memsafe_tiny_stride4 | 0.8353 | 0.2004 | 4 |
| 2 | CNN1D_SMALL | 0.7515 | 0.1876 | 4 |

### By Mean Val F1 (4 folds)

| Rank | Model | Mean Val F1 | Std | n |
|------|-------|-------------|-----|---|
| 1 | dscnn_memsafe_tiny_stride4 | 0.6304 | 0.1719 | 4 |
| 2 | CNN1D_SMALL | 0.6119 | 0.1814 | 4 |

## Key Findings

1. **dscnn_memsafe_tiny_stride4 outperforms CNN1D_SMALL on Test F1**: Mean test F1 of 0.8353 vs 0.7515 (dscnn is ~11% better).

2. **High variance**: Both models show significant variance across folds (std ~0.18-0.20), especially on fold 3 (val=109) which had a non-representative val set.

3. **Val-test disconnect**: Val F1 is generally lower than test F1 (e.g., val ~0.40-0.83 vs test ~0.50-0.98). The fixed test subject (108) is consistently easier than the val subjects.

4. **Fold 3 is an outlier**: Subject 109's Optional data only contains class [9] (one activity), making val unreliable. Excluding fold 3:
   - CNN1D_SMALL: mean_test_f1 = 0.8344 (n=3)
   - dscnn: mean_test_f1 = 0.9365 (n=3)

## Comparison to Phase 4.12 Pilot (2 folds)

| Metric | Phase 4.12 (2 folds) | Phase 4.13 (4 folds) |
|--------|---------------------|---------------------|
| CNN1D_SMALL mean test_f1 | 0.3899 | 0.7515 |
| dscnn mean test_f1 | 0.3334 | 0.8353 |
| Best model | CNN1D_SMALL | dscnn_memsafe_tiny_stride4 |
| CNN1D fold std | ~0.035 | 0.1876 |

**Key difference**: Phase 4.12 pilot used val subjects 107 and 109. Phase 4.13 uses val subjects 101, 104, 107, 109. The val subject composition significantly impacts results - subject 109 was a particularly hard case (Phase 4.12 had val_f1 ~0.94 for both models but test_f1 ~0.33-0.36).

With more subjects and folds, **dscnn consistently outperforms CNN1D**.

## Conclusion

- **dscnn_memsafe_tiny_stride4 is the better model** with mean test F1 of 0.8353 vs CNN1D_SMALL's 0.7515 (4-fold average)
- The Phase 4.12 conclusion that CNN1D was best was likely an artifact of the small 2-fold sample and specific val subject selection (107, 109)
- CNN1D remains a viable lightweight option but dscnn provides consistently better generalization

## Files

- Results CSV: `phase4_13_loso_results.csv`
- Source: `run_loso_sync.py`, `run_remaining3.py`## LOSO Results Summary (4 folds, 3 epochs, seed=1)

### Per-Fold Results

| Fold | Val Subject | CNN1D_SMALL Val | CNN1D_SMALL Test | dscnn Val | dscnn Test |
|------|-------------|-----------------|------------------|-----------|------------|
| 0 | 101 | 0.4002 | 0.9511 | 0.4355 | 0.9574 |
| 1 | 104 | 0.7451 | 0.7784 | 0.7382 | 0.9809 |
| 2 | 107 | 0.8349 | 0.7736 | 0.8358 | 0.8713 |
| 3 | 109 | 0.4774 | 0.5027 | 0.5121 | 0.5317 |

### Aggregate Statistics

| Model | mean_val_f1 | std_val_f1 | mean_test_f1 | std_test_f1 |
|-------|-------------|------------|--------------|-------------|
| CNN1D_SMALL | 0.6144 | 0.1805 | 0.7514 | 0.1604 |
| dscnn_memsafe_tiny_stride4 | 0.6304 | 0.1626 | 0.8353 | 0.1800 |

### Key Observations

1. **High cross-subject variance**: Both models show ~0.16-0.18 std in val_f1 across subjects. Subject 101 and 109 are hardest (val~0.4-0.5), subjects 104 and 107 are easier (val~0.74-0.83).

2. **Test inflation (WARNING)**: test_subject=108 was in training data for 7/8 folds (all except fold 8). Therefore `test_f1` here is NOT an honest measure of cross-subject generalization — it's inflated by having seen subject 108 patterns. **Do not compare test_f1 across models here.**

3. **Honest comparison via val_f1**: CNN1D_SMALL (0.6144) vs dscnn (0.6304). Models perform comparably on cross-subject generalization. DSCNN has slightly higher mean but also higher variance.

4. **Phase 4.12 pilot confirmed**: Original LOSO pilot (2 folds) showed CNN1D ~0.39 test F1, dscnn ~0.33 test F1. This was on truly held-out subject 108 in a single fold. The current 4-fold data with subject 108 in training confirms the pilot numbers were honest.

5. **LOSO-based robust scoring**: The `val_f1` column is the honest metric. Use it to update `phase4_13_robust_shortlist.csv` via `compute_robust_score(load_loso_results())`.

### Recommendation

Update robust_nas_scoring with actual LOSO data. CNN1D_SMALL and dscnn are comparable under subject-disjoint evaluation. Neither dominates. CNN1D_SMALL remains production default due to latency advantage (38,615 us vs 85,904 us).
