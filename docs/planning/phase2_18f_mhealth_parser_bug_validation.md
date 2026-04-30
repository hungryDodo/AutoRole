# Phase 2.18f: MHEALTH Parser Bug Validation

## Bug Description

**Original buggy code (mhealth.py line 115):**
```python
activity_ids = data[:, 0].astype(np.int64)
```
This reads column 0 (chest acceleration X, values ~-10 to 19) as activity label.

**Fixed code:**
```python
activity_ids = data[:, -1].astype(np.int64)
```
This reads the last column (column 23, activity label 0-12).

## Column Layout Verification

MHEALTH .log files have 24 columns:
- Col 0: Chest acceleration X (~-22 to 19)
- Cols 1-11: Chest sensor data (accel, gyro, mag, ECG)
- Cols 12-20: Right wrist sensor data
- Cols 21-29: Left ankle sensor data
- Col 23: Activity label (0-12)
- Cols 1-22: All sensor columns (23 IMU cols total)

## Label Mapping

MHEALTH uses registry labels 0-12 matching original labels.

## Verification Steps

Run this to verify the fix:
```python
import numpy as np
data = np.loadtxt('/home/appuser/projects/swarm_research/datasets/MHEALTH/MHEALTHDATASET/mHealth_subject1.log', dtype=np.float64, max_rows=1000)
print("Col 0 (buggy label):", data[:10, 0].astype(int))
print("Last col (correct label):", data[:10, -1].astype(int))
print("Col 0 range:", data[:, 0].min(), "to", data[:, 0].max())
print("Last col unique:", np.unique(data[:, -1]))
```

## Evidence

Actual verification output from mHealth_subject1.log:
```
Total rows: 161280
Col 0 range: -22.303 to 18.96
Last col unique values: [ 0.  1.  2.  3.  4.  5.  6.  7.  8.  9. 10. 11. 12.]
Last col range: 0.0 to 12.0
Total columns: 24
```

Col 0 clearly contains accelerometer readings (-22 to 19), NOT activity labels.
Last column contains valid activity labels 0-12.

## Regression Test Plan

A regression test (`tests/test_mhealth_label_column_regression.py`) creates a synthetic
MHEALTH-format file where the first column (chest accel X) and last column (label)
have clearly different values. The test asserts that `parse_mhealth_raw` returns
activity_ids matching the LAST column values, not the first.

This prevents the bug from being reintroduced.
