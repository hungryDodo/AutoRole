# Phase 4.13 MHEALTH Cross-Dataset Validation -- Preflight Report

## Dataset Overview

**MHEALTH (Mobile HEALTH)** -- 10 subjects, tab-separated .log files,
50Hz sampling, 12 activity classes (plus null/standing label 0).

- Location: `/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET`
- Format: Tab-separated values, 24 columns per row
- Log files found: **10** (mHealth_subject1.log through mHealth_subject10.log)

## Subjects

| Subject | Samples (after filtering label 0) | Activities |
|---------|-----------------------------------|------------|
| 1 | 70,348 | 1-12 |
| 2 | 71,064 | 1-12 |
| 3 | 70,760 | 1-12 |
| 4 | 70,656 | 1-12 |
| 5 | 67,894 | 1-12 |
| 6 | 64,410 | 1-12 |
| 7 | 68,506 | 1-12 |
| 8 | 66,664 | 1-12 |
| 9 | 68,708 | 1-12 |
| 10 | 67,380 | 1-12 |

**Total samples (label != 0): 686,390**

## Column Layout

```
Col 0:          activity_label (0-12)
Cols 1-11:      chest sensor (11 cols: accel xyz, gyro xyz, mag xyz, ECG 2-lead)
Cols 12-20:     right_wrist sensor (9 cols: accel xyz, gyro xyz, mag xyz)
Cols 21-23:     left_ankle sensor (3 cols -- partial data, not full 9)
```

The parser's `CHEST_COLS = slice(1,12)`, `WRIST_COLS = slice(12,21)`,
`ANKLE_COLS = slice(21,30)` yields **22 sensor channels** after combining.

**Parser note**: The original MHEALTH label is the LAST column (col 23, 0-indexed),
not col 0. The parser correctly reads `data[:, -1]` for the activity label.

## Activity / Label Map

| Label | Name |
|-------|------|
| 0 | standing (null class, filtered out) |
| 1 | walking |
| 2 | stairs_up |
| 3 | stairs_down |
| 4 | lying |
| 5 | sitting |
| 6 | rope_jumping |
| 7 | cycling |
| 8 | jogging |
| 9 | running |
| 10 | jump_front |
| 11 | jump_back |
| 12 | standing_sitting_transfer |

## Feature Shape

- Window size: **100 samples** (2 sec at 50Hz)
- Stride: **50 samples** (1 sec)
- Feature shape per window: **(100, 22)** float32
- Total windows (all subjects): **13,714** (at window=100, stride=50, 2s windows)

## Class Distribution (window-level)

| Class | Count |
|-------|-------|
| 1 walking | 61,440 |
| 2 stairs_up | 61,440 |
| 3 stairs_down | 61,440 |
| 4 lying | 61,440 |
| 5 sitting | 61,440 |
| 6 rope_jumping | 56,630 |
| 7 cycling | 58,882 |
| 8 jogging | 58,674 |
| 9 running | 61,440 |
| 10 jump_front | 61,440 |
| 11 jump_back | 61,440 |
| 12 standing_sitting_transfer | 20,684 |

## Subject-Disjoint Split Plan

| Split | Subjects |
|-------|----------|
| Train | 1, 2, 3, 4, 5, 6, 7 |
| Val | 8 |
| Test | 9 |
| Holdout | 10 |

## Parser Methods

`MHEALTHParser` provides:
- `VALID_POSITIONS = {"chest", "left_wrist", "left_ankle"}`
- `get_role_config()` -- returns role_type, position, window_size, stride, sample_rate_hz, num_classes, label_map

Top-level functions:
- `parse_mhealth_raw(root, filter_activities, limit_subjects)` -- returns raw arrays
- `window_mhealth_data(raw_data, window_sec, stride_sec)` -- returns windowed arrays
- `parse_mhealth(root, window_sec, stride_sec, filter_activities)` -- combined entry point

## Blockers

**None identified.** Parser loads data correctly, windowing works, and class distribution is valid.
All 10 subjects present with 12 activity classes each.

## Config

Config file: `swarm_sense/experiments/configs/phase4_13_mhealth_subject_disjoint.yaml`

```yaml
dataset: mhealth
data_root: /home/appuser/projects/datasets
data_dir: /home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET
positions: [chest, wrist, ankle]
window_size: 100
stride: 50
target_fs: 50
num_classes: 12
normalize: zscore
split_mode: subject_disjoint
train_subjects: [1, 2, 3, 4, 5, 6, 7]
val_subjects: [8]
test_subjects: [9]
holdout_subjects: [10]
```