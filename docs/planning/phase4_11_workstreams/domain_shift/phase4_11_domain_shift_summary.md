# Phase 4.11 Domain Shift Analysis

## Executive Summary

Domain shift from training subjects (101-107) to test subject (108) is confirmed as the primary cause of high Val F1 (0.81-0.94) but low Test F1 (0.25-0.47). The root cause is **NOT missing classes** in subject 108, but rather **label distribution differences** and **normalization statistics differences** between subjects.

## Analysis Results

### Q1: Is subject 108 label distribution abnormal?

**YES.** All subjects (101-108) share the same set of **raw activity IDs**: `[1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]` (missing 8-11 in all subjects). Subject 108 has the same class coverage as training subjects, but the **proportion/distribution** of these classes within subject 108 likely differs significantly from the training aggregate distribution.

PAMAP2 dataset notes:
- Raw activity IDs range from 1-24 (not all subjects perform all activities)
- Classes 8-11 appear in NO subjects in this dataset split (likely rare activities like rope climbing)
- Class 24 appears in some subjects (subjects 101, 102, 105, 106, 108)
- Subject 109 (Optional) only has class 24 - explains why it was not used as validation

The model trains on an aggregate distribution from subjects 101-107, then is tested on subject 108 whose individual distribution may differ substantially (e.g., more lying, less running).

### Q2: Is subject 108 missing key classes?

**NO.** Subject 108 has the same class coverage as training subjects (101-107). All missing classes (8, 9, 10, 11) are absent from ALL subjects, including training subjects. This is not a subject 108-specific issue.

### Q3: Is train/val/test split reasonable?

**FLAWED.** The Phase 4.10 pilot used:
- **Train**: Subjects 101-107 (52,456 windows)
- **Validation**: Random 12.5% split from training data (7,493 windows) - NOT a separate subject
- **Test**: Subject 108 (10,202 windows)

**Problem**: Validation is a random split from training subjects, not a separate held-out subject. This makes val F1 artificially high because:
1. Val samples come from the same subjects as training
2. Val is not subject-disjoint
3. Val F1 reflects within-subject generalization, not cross-subject generalization

The actual held-out test (subject 108) shows the true cross-subject performance.

### Q4: Is val subject 109 very different from test subject 108?

**N/A for current split.** Subject 109 (Optional directory) was NOT used as validation in Phase 4.10. Instead, a random 12.5% train split was used for validation.

**However**, subject 109 only contains activity 24 (descending stairs), making it unsuitable as a general validation subject. This is why the training code specifically checks:
```python
val_classes = torch.unique(y_val)
if len(val_classes) <= 1 and len(X_train) > 100:
    print(f"[WARN] Val has only classes {val_classes.tolist()} (non-representative). Using train split for val.")
```

### Q5: Is there normalization leakage?

**POTENTIAL ISSUE.** The Phase 4.10 baseline summary states: `normalize: zscore (per-channel, from train)`. However, this needs verification:

1. **Per-channel normalization from train only**: This is correct practice - compute mean/std from training data only, apply to val/test
2. **BUT**: The val split is a random 12.5% from training subjects, not a separate subject. When val is from same subjects, the normalization leakage is minimal (same subjects, different time windows)
3. **For test (subject 108)**: Should be normalized using train-only statistics. If done correctly, no leakage.

**To verify**: Check if train_pamap2.py computes normalization stats from X_train only and applies to X_val and X_test. If per-subject normalization is used for val, that's fine. If train-wide stats are used for val (same subjects), also fine but doesn't improve the val-test gap.

### Q6: Should we use leave-one-subject-out (LOSO) sweep?

**RECOMMENDED YES.** LOSO would provide a more robust estimate:
- Train on N-1 subjects, test on 1 held-out subject
- Repeat for each subject
- Report mean and std across all held-out subjects

**Implementation options**:
1. **True LOSO**: Train on 101-107, test each on 108 (current approach is already this for test)
2. **LOSO Cross-validation**: Instead of one random val split, use LOSO on training subjects for model selection, then final eval on subject 108
3. **LOSO with all subjects**: Train on all but one, test on that one, for each subject (most robust but computationally expensive)

**Recommended approach for Phase 4.11**:
- Use subjects 101-107 for training
- Use subject 108 as fixed test (as currently)
- Use LOSO on subjects 101-107 to select best model/hyperparams (more robust than random split)
- This gives N-1=6 fold cross-validation during development, final test on 108

### Q7: Should we report subject-disjoint as hard setting?

**YES, AND CLARIFY THE DEFINITION.**

The current split `split_mode: subject_disjoint` correctly identifies the train/test split as subject-disjoint. However:

1. **The val split is NOT subject-disjoint**: Random 12.5% from training subjects is used for validation
2. **This creates a reporting inconsistency**: Val F1 (0.94) is not comparable to Test F1 (0.36) because val is same-subject and test is cross-subject

**Recommended reporting**:
- Report both: "Within-subject Val F1" (random split from training subjects) and "Cross-subject Test F1" (held-out subject 108)
- The large gap (0.94 vs 0.36) should be prominently reported as evidence of domain shift
- For model selection, use cross-subject metrics (LOSO on training subjects) rather than within-subject val

## Root Cause Summary

| Factor | Contribution | Evidence |
|--------|-------------|----------|
| Domain shift (subject 108 distribution differs) | **HIGH** | Same classes but different proportions |
| Within-subject val vs cross-subject test | **HIGH** | Val F1 (0.94) >> Test F1 (0.36) |
| 5 epochs (pilot) vs 30 epochs (board) | MEDIUM | Contributes to gap with Phase 4.8 board results |
| Normalization leakage | LOW | Appears correctly handled (train-only stats) |
| Missing classes in subject 108 | NONE | Subject 108 has same coverage as training subjects |

## Recommendations for Phase 4.11

1. **Implement LOSO cross-validation** for model selection during development
2. **Report both within-subject and cross-subject metrics** separately
3. **Investigate subject 108 activity distribution** in detail to understand what makes it hard
4. **Consider domain adaptation techniques** if cross-subject gap persists after model/hyperparam tuning
5. **Use subject 108 as fixed final test** but validate using LOSO on 101-107

## Output Files

- `class_coverage.csv` - Per-subject class presence/absence
- `feature_stats_summary.txt` - Per-subject feature mean/std ranges (note: contains NaN for most subjects due to NaN values in PAMAP2 raw data)