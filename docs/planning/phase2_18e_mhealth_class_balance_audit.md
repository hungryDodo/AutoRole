# Phase 2.18e: MHEALTH Class Balance Audit

## Summary

MHEALTH dataset has **extreme class imbalance** where class 0 dominates ~96% of windows after preprocessing.

---

## 1. Raw MHEALTH Label Distribution (Before Windowing)

Based on manual parsing of the MHEALTH log files (label is in last column, not column 0 as the parser currently reads):

| Class | Activity | Raw Samples | Percentage |
|-------|----------|-------------|------------|
| 0 | standing/null | 126,106 | 78.2% |
| 1 | walking | 3,072 | 1.9% |
| 2 | stairs_up | 3,072 | 1.9% |
| 3 | stairs_down | 3,072 | 1.9% |
| 4 | lying | 3,072 | 1.9% |
| 5 | sitting | 3,072 | 1.9% |
| 6 | rope_jumping | 3,072 | 1.9% |
| 7 | cycling | 3,072 | 1.9% |
| 8 | jogging | 3,379 | 2.1% |
| 9 | running | 3,072 | 1.9% |
| 10 | jump_front | 3,072 | 1.9% |
| 11 | jump_back | 3,072 | 1.9% |
| 12 | standing_sitting_transfer | 1,075 | 0.7% |
| **Total** | | **161,280** | 100% |

**Note:** Raw data per subject: 161,280 samples (at 50Hz ~54 minutes per subject, 10 subjects = ~9 hours total)

---

## 2. Windowed Class Distribution (After Preprocessing)

After 10-second windows with 5-second stride (filter_activities=True, standing class 0 excluded):

```
Train class counts: [6285   59   63   24   29   22    9    5    2    6    1    0    0]
Test class counts:  [2710   50   16   56   14    6    4    1    4    3    1    0    0]
Total class counts:[8995  109   79   80   43   28   13    6    6    9    2    0    0]
```

### Train Split Analysis
| Class | Train Count | Percentage |
|-------|-------------|------------|
| 0 | 6,285 | 96.6% |
| 1 | 59 | 0.9% |
| 2 | 63 | 1.0% |
| 3 | 24 | 0.4% |
| 4 | 29 | 0.4% |
| 5 | 22 | 0.3% |
| 6 | 9 | 0.1% |
| 7 | 5 | 0.08% |
| 8 | 2 | 0.03% |
| 9 | 6 | 0.09% |
| 10 | 1 | 0.02% |
| 11 | 0 | 0% |
| 12 | 0 | 0% |
| **Total** | **6,505** | 100% |

### Test Split Analysis
| Class | Test Count | Percentage |
|-------|-------------|------------|
| 0 | 2,710 | 94.6% |
| 1 | 50 | 1.7% |
| 2 | 16 | 0.6% |
| 3 | 56 | 2.0% |
| 4 | 14 | 0.5% |
| 5 | 6 | 0.2% |
| 6 | 4 | 0.1% |
| 7 | 1 | 0.03% |
| 8 | 4 | 0.1% |
| 9 | 3 | 0.1% |
| 10 | 1 | 0.03% |
| 11 | 0 | 0% |
| 12 | 0 | 0% |
| **Total** | **2,865** | 100% |

---

## 3. Critical Observations

1. **Class 0 dominates**: Even though `filter_activities=True` should exclude standing (class 0), it still appears with 6,285 train and 2,710 test windows. This suggests the parser bug (reading column 0 instead of last column as label) is causing class 0 to not be properly filtered.

2. **Classes 11 and 12 are completely missing**: After windowing, no windows for classes 11 or 12 exist in either train or test.

3. **Extreme imbalance ratio**: Class 0 is ~300x more prevalent than rare classes (6,285 vs 1-63 for others).

4. **Train/Test split**: Uses subject-based split (subject % 10 >= 7 → test), so subject overlap is avoided.

---

## 4. Balanced Target Recommendation

For meaningful model training and router validation:

| Metric | Value |
|--------|-------|
| Target train per class | 200 |
| Target test per class | 100 |
| Expected train total | ~2,600 (13 classes × 200, some may have fewer) |
| Expected test total | ~1,300 (13 classes × 100, some may have fewer) |

**Note:** Classes 11 and 12 have 0 windows after windowing, so they cannot be balanced. The balanced sampling will only include classes that have available windows.

---

## 5. Parser Bug Identified

The `parse_mhealth_raw()` function in `swarm_sense/datasets/parsers/mhealth.py` has a bug:

- **Expected**: Column 24 (last column) contains activity label per MHEALTH README
- **Actual**: Code reads column 0 (`activity_ids = data[:, 0]`) which is chest acceleration X
- **Impact**: The filter_activities=True check uses wrong column, so class 0 (standing) is not properly excluded

**Fix needed**: Change line 115 from:
```python
activity_ids = data[:, 0].astype(np.int64)
```
to:
```python
activity_ids = data[:, -1].astype(np.int64)
```

This is a **separate issue** from the class-balanced sampling implementation.