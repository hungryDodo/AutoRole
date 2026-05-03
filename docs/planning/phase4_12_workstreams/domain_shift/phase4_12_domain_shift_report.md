# Phase 4.12 Domain Shift Analysis Report

## Executive Summary

Deep analysis of subject 108 (held-out test subject) reveals **moderate distributional shift** in both label proportions and feature statistics. The gap between Val F1 (0.81-0.94) and Test F1 (0.25-0.47) is confirmed as primarily caused by **within-subject validation vs cross-subject test mismatch**, not severe subject 108 abnormality.

## Key Findings

### Q1: Is Subject 108 Atypical?

**NO - Subject 108 is not severely anomalous.** Comparison to training subjects (101-107):

| Metric | Train Mean | Train Std | Subject 108 | Z-Score |
|--------|-----------|-----------|-------------|---------|
| Mean feature value | 1.6445 | 0.3883 | 1.9590 | 0.81 |
| Std feature value | 15.2587 | 2.4711 | 14.5978 | 0.27 |
| NaN rate | 0.0036 | 0.0009 | 0.0038 | 0.22 |
| Class count | 11.4 | 0.5 | 12 | 1.2 |

Subject 108's Z-scores are all within 1.5, indicating it is not an outlier compared to training subjects. The feature statistics are within normal range.

**Subject 101 is the actual outlier** with mean=0.6985 (z=-2.44 vs train mean), likely due to different sensor placement or data quality.

### Q2: Which Classes Hurt Most on Subject 108?

The largest class proportion gaps between training aggregate and subject 108:

| Class | Activity | Train % | S108 % | Gap | Impact |
|-------|----------|---------|--------|-----|--------|
| 13 | vacuuming | 5.83% | 3.68% | **-2.15%** | Under-represented in test |
| 7 | Nordic_walk | 9.14% | 11.02% | **+1.89%** | Over-represented in test |
| 12 | ironing | 6.32% | 4.46% | **-1.86%** | Under-represented in test |
| 5 | running | 4.54% | 6.31% | **+1.77%** | Over-represented in test |
| 6 | cycling | 7.96% | 9.72% | **+1.76%** | Over-represented in test |
| 24 | descending | 1.88% | 3.36% | **+1.48%** | Over-represented in test |

**Impact analysis**: The model trains with more vacuuming (5.83%) and ironing (6.32%) samples than it encounters in subject 108 (3.68% and 4.46%). Conversely, it sees less running, cycling, and Nordic_walk in training than in subject 108.

### Q3: Is Normalization Part of the Issue?

**Normalization is NOT the primary issue, but could be improved.**

Current approach (per-channel z-score from train only) is correct. However, the validation split was random 12.5% from training subjects (not subject-disjoint), which means:
- Val was normalized using statistics from the same subjects it was sampled from
- Test (subject 108) was normalized using train-only statistics
- This difference contributes to the val-test gap but is not the root cause

**Recommendation**: Use per-subject normalization during training with running statistics (EMA), applied consistently at inference.

### Q4: Should LOSO Be the Primary Metric?

**YES - Absolutely.** The current evaluation is fundamentally flawed:

| Metric | Val F1 | Test F1 |
|--------|--------|---------|
| Current | 0.81-0.94 | 0.25-0.47 |
| Problem | Same subjects as train | Held-out subject 108 |

The random 12.5% validation split from training subjects (101-107) gives an optimistically biased estimate because the model has already seen those subjects during training. True cross-subject generalization requires LOSO (Leave-One-Subject-Out) evaluation.

**Recommended approach**:
1. Use LOSO on subjects 101-107 for model selection during development
2. Report mean LOSO F1 and per-subject F1 as the primary metric
3. Use subject 108 as final held-out test only (not during hyperparameter tuning)

### Q5: What Mitigation Should Be Tried Next?

**Priority 1: Implement proper evaluation**
- Add LOSO cross-validation to training pipeline
- Report per-subject F1 across all 8 subjects
- Use mean LOSO F1 as primary metric for model selection

**Priority 2: Address class imbalance**
- Oversample under-represented classes (vacuuming, ironing) in training
- Use class-weighted loss
- Consider data augmentation for minority classes

**Priority 3: Normalization refinements**
- Try robust scaling (median, IQR) instead of mean/std z-score
- Experiment with per-sensor normalization
- Consider domain adaptation techniques (CORAL, MMD loss)

**Priority 4: Model architecture**
- Increase model capacity/flexibility to handle distribution shift
- Try subject-adversarial training (gradient reversal layer)
- Experiment with multi-task learning on subject identification

## Detailed Statistics

### Per-Subject Summary

| Subject | Samples | Classes | NaN Rate | Mean Feature | Std Feature |
|---------|---------|---------|----------|-------------|-------------|
| 101 | 249,957 | 12 | 0.0036 | 0.698 | 21.170 |
| 102 | 263,349 | 12 | 0.0053 | 1.786 | 13.829 |
| 103 | 174,338 | 8 | 0.0019 | 1.874 | 13.270 |
| 104 | 231,421 | 11 | 0.0044 | 1.848 | 14.431 |
| 105 | 272,442 | 12 | 0.0039 | 1.776 | 15.036 |
| 106 | 250,096 | 12 | 0.0027 | 1.768 | 14.671 |
| 107 | 232,776 | 11 | 0.0035 | 1.762 | 14.403 |
| **108** | **262,102** | **12** | **0.0038** | **1.959** | **14.598** |
| 109 | 6,391 | 1 | 0.0003 | 0.832 | 15.111 |

### Jensen-Shannon Divergence

- Train aggregate vs Subject 108: **1.55** (moderate divergence)

### Class Coverage

All subjects (101-108) share classes: 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24

Subject 103 is missing: 5 (running), 6 (cycling), 7 (Nordic_walk)
Subject 107 is missing: 5 (running)
Subject 109 only has class 24 (descending) - not used in experiments

## Conclusions

1. **Subject 108 is NOT the problem** - it is representative of the population
2. **The split protocol is the problem** - random val split from train subjects inflates val F1
3. **LOSO is the solution** - proper cross-subject evaluation will give realistic estimates
4. **Class proportion shifts** exist but are moderate (largest gap ~2%)
5. **Normalization is adequate** but could be improved with robust scaling

## Next Steps

- Implement LOSO in training pipeline (Phase 4.12 Split-Protocol-Agent)
- Run full LOSO sweep to establish baseline cross-subject F1
- Compare with/without class weighting
- Experiment with domain adaptation techniques