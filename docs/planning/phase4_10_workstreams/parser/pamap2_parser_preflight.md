# PAMAP2 Parser Preflight Report

**Date:** 2026-05-03
**Agent:** Phase 4.10 PAMAP2-Parser-Agent
**Task:** Validate that PAMAP2 parser can load real PAMAP2 data (read-only)

---

## 1. Actual Data Path Used

```
/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/
```

Protocol directory contains 9 subject files (subject101.dat through subject109.dat).

---

## 2. Subjects Found

All 8 protocol subjects found: **101, 102, 103, 104, 105, 106, 107, 108**

Subject 109 (optional) also exists at the same path but contains non-standard activity IDs (0 and 24 only, no IDs 1-12), so it is excluded by the parser's filter. Validation split assignment for subject 109 would require custom handling outside the standard parser.

---

## 3. Train/Val/Test Split

Parser uses subject-disjoint split: `subject_id % 10 >= 8` -> test, else train.

| Split | Subjects | Raw Samples |
|-------|----------|-------------|
| Train | 101, 102, 103, 104, 105, 106, 107 | 2,376,332 (86.4%) |
| Test  | 108 | 372,718 (13.6%) |

The standard parser does not produce a separate validation split. For the provided config (val_subjects: [109]), validation data must be sourced separately since subject 109 has no valid labeled activity samples.

---

## 4. Sample/Window Counts

**Raw samples after activity filtering (activityId != 0, activityId in 1-12):**
- Total: 2,749,050 samples across 8 subjects
- 27 features (9 per position: accel xyz + gyro xyz + mag xyz)

**Windowed output (parse_pamap2 with window_sec=5.12, stride_sec=2.56, 100Hz):**
- Window size: 512 samples (5.12s × 100Hz)
- Stride: 256 samples (2.56s × 100Hz)
- Total windows: **10,726**
  - Train windows: 9,272
  - Test windows: 1,454

---

## 5. Label Distribution

12 activity classes exist in the PAMAP2 label map (IDs 1-12), but only 8 appear in the protocol data:

| Registry Label | Activity ID | Name | Raw Samples | % |
|---------------|-------------|------|-------------|---|
| 0 | 1 | lying | 385,046 | 14.0% |
| 1 | 2 | sitting | 370,376 | 13.5% |
| 2 | 3 | standing | 379,862 | 13.8% |
| 3 | 4 | walking | 477,522 | 17.4% |
| 4 | 5 | running | 196,398 | 7.1% |
| 5 | 6 | cycling | 329,200 | 12.0% |
| 6 | 7 | Nordic walking | 376,214 | 13.7% |
| 7-10 | 8-10 | stairs/vacuum/ironing | 0 | 0% |
| 11 | 12 | rope jumping | 234,432 | 8.5% |

Note: Activities 8 (ascending stairs), 9 (descending stairs), 10 (vacuum cleaning), and 11 (ironing) are absent from protocol subjects 101-108.

---

## 6. NaN Count

| Field | NaN Count | Total | % Missing |
|-------|-----------|-------|-----------|
| raw_X (IMU features) | 339,714 | 2,749,050 × 27 = 74,224,350 | 0.46% |
| heart_rate | 2,498,044 | 2,749,050 | 90.9% |

The 339,714 NaN values in raw_X represent intermittent sensor dropouts and are spread across all sensors/positions. Windowing amplifies this: windowed X contains 678,294 NaN values (some windows fully NaN).

---

## 7. Per-Position Feature Shape

All positions have equal shape: (2,749,050, 9) per position

| Position | Columns | Channels |
|----------|---------|----------|
| hand | raw_X[:, 0:9] | acc_x/y/z, gyro_x/y/z, mag_x/y/z |
| chest | raw_X[:, 9:18] | acc_x/y/z, gyro_x/y/z, mag_x/y/z |
| ankle | raw_X[:, 18:27] | acc_x/y/z, gyro_x/y/z, mag_x/y/z |

---

## 8. Read-Only Safety Assessment

**YES — data can be loaded read-only safely.**

- The parser uses `np.loadtxt()` which reads files without modification
- No writes occur to the dataset directory
- Subject files are only read, never written or renamed
- Parallel read access would be safe (read-only, no locking required)

---

## 9. Exact Command Used

```python
/opt/conda/bin/python - <<'PY'
import sys
import numpy as np
sys.path.insert(0, '/home/appuser/projects/AutoRole')

from pathlib import Path
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2_dat, parse_pamap2

root = Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol')

# Raw data preflight
raw_data = parse_pamap2_dat(root, filter_activities=True)
print("raw_X shape:", raw_data['raw_X'].shape)
print("y unique:", sorted(set(raw_data['y'])))
print("subject_ids:", sorted(set(raw_data['subject_id'])))
# ... (label distribution, NaN counts, per-position shapes)

# Full windowed parse
result = parse_pamap2(root, window_sec=5.12, stride_sec=2.56)
print("X shape:", result['X'].shape)
# ...
PY
```

---

## 10. Errors Encountered

**Error 1: np not imported in first attempt**
- Tried to use `np.isnan()` without importing `numpy as np`
- Fixed by adding `import numpy as np` at top of script

**Error 2: f-string syntax error**
- Had `f"  chest [:, 9:18] -> shape {raw_data['raw_X'][:, 9:18].shape}"` which contained unescaped `}` inside f-string braces
- Fixed by using `% formatting` or breaking out of f-string expressions

**No other errors encountered. Parser loaded all 8 protocol subjects successfully.**

---

## Summary

The PAMAP2 parser at `swarm_sense/datasets/parsers/pamap2.py` successfully loads real PAMAP2 protocol data from `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/`. It extracts 27 IMU features (9 per position: accel + gyro + mag) from the 54-column raw format and produces windowed output suitable for training. Data access is fully read-only safe. Key limitations: heart rate is 91% NaN, activities 8-11 (stairs/vacuum/ironing) are absent from protocol data, and subject 109 has no valid labeled samples for validation split.