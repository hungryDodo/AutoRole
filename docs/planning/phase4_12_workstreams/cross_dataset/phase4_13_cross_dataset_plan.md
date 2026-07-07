# Phase 4.13 Cross-Dataset Validation Plan

**Date**: 2026-05-03
**Phase**: 4.12 preparation → 4.13 execution
**Goal**: Validate trained models on MHEALTH and USC-HAD (CWRU not available) to test cross-dataset generalization.

---

## 1. MHEALTH Dataset Validation

### Dataset Profile
- **Path**: `/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET`
- **Format**: `.log` files (10 subjects: 1-10)
- **Sampling rate**: 50 Hz
- **Channels**: 29 total (chest: 11 incl. ECG, wrist: 9, ankle: 9)
- **Classes**: 12 activities (labels 1-12, filtered from 0-12 original)

### Activity Label Mapping (MHEALTH → Registry)
| MHEALTH ID | Registry ID | Activity Name |
|------------|-------------|---------------|
| 1 | 0 | walking |
| 2 | 1 | stairs_up |
| 3 | 2 | stairs_down |
| 4 | 3 | lying |
| 5 | 4 | sitting |
| 6 | 5 | rope_jumping |
| 7 | 6 | cycling |
| 8 | 7 | jogging |
| 9 | 8 | running |
| 10 | 9 | jump_front |
| 11 | 10 | jump_back |
| 12 | 11 | standing_sitting_transfer |

Note: Label 0 (standing) is filtered as null/no-activity class.

### MHEALTH-Specific Role Config
- `role_type`: `perception_har`
- `position`: `left_ankle` (or `chest`, `left_wrist` configurable)
- `sample_rate_hz`: 50
- `num_classes`: 12 (registry 0-11)

### Preflight Results (2026-05-03)
- 10 subjects found: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
- X shape per subject parsing: (686390, 22) total raw after filtering
- All 12 activity classes present (IDs 1-12)
- Parser: `swarm_sense.datasets.parsers.mhealth.MHEALTHParser` ✓

---

## 2. USC-HAD Dataset (Not CWRU)

### Important Finding
CWRU (Case Western Reserve University) bearing data was **NOT found** in the datasets directory. The only `.mat` files present belong to **USC-HAD** (University of Southern California Human Activity Dataset).

### USC-HAD Dataset Profile
- **Path**: `/home/appuser/projects/datasets/USC_HAD/USC-HAD`
- **Format**: `.mat` files (840 total files across 14 subjects)
- **Structure**: Subject{S}/a{X}t{Y}.mat where:
  - X = activity number (1-12)
  - Y = trial number (1-5)
- **Subjects**: 14 (Subject1 - Subject14)
- **Activities**: 12 per subject, 5 trials each
- **Sampling rate**: 50 Hz (accelerometer + gyroscope)

### USC-HAD Activity Mapping
| Original ID | Registry ID | Activity Name |
|-------------|-------------|---------------|
| 1 | 0 | walking |
| 2 | 1 | climbing_stairs |
| 3 | 2 | descending_stairs |
| 4 | 3 | jumping |
| 5 | 4 | lying |
| 6 | 5 | standing |
| 7 | 6 | sitting |
| 8 | 7 | running |
| 9 | 8 | walking_side |
| 10 | 9 | walking_static |
| 11 | 10 | jogging |
| 12 | 11 | braiding |

### USC-HAD Limitations
- `.mat` files require scipy/h5py to load (not scipy available in current env)
- No parser exists in `swarm_sense/datasets/parsers/` for USC-HAD
- Will need new parser implementation before Phase 4.13 USC-HAD validation
- **Blocker**: scipy is not installed in the current conda environment

---

## 3. Cross-Dataset Role Mapping

### Expected Overlapping Activities

| Activity Category | PAMAP2 | MHEALTH | USC-HAD |
|-------------------|--------|---------|---------|
| walking | ✓ (4) | ✓ (1) | ✓ (1, 9, 10) |
| running | ✓ (5) | ✓ (9) | ✓ (8) |
| sitting | ✓ (2) | ✓ (5) | ✓ (7) |
| standing | ✓ (3) | ✓ (0→filtered) | ✓ (6) |
| lying | ✓ (1) | ✓ (4) | ✓ (5) |
| cycling | ✓ (6) | ✓ (7) | ✗ |
| stairs_up | ✓ (8) | ✓ (2) | ✗ |
| stairs_down | ✓ (9) | ✓ (3) | ✓ (3) |
| jumping | ✗ | ✓ (10,11) | ✓ (4) |

### Role Mapping Strategy
1. Models trained on PAMAP2 (12 classes, positions: hand/chest/ankle)
2. Validate on MHEALTH (12 classes, positions: chest/wrist/ankle)
3. Validate on USC-HAD (12 classes, positions: torso)

### Sensor Position Alignment
- PAMAP2: hand, chest, ankle
- MHEALTH: chest, left_wrist, left_ankle
- USC-HAD: torso (single sensor location)

---

## 4. Blocker for Phase 4.13

### Critical Blockers
1. **No scipy in conda env**: Cannot load USC-HAD `.mat` files
   - Command: `conda install scipy` or `pip install scipy`
   - Alternative: Implement USC-HAD parser that uses numpy only

2. **No USC-HAD parser**: `swarm_sense/datasets/parsers/usc_had.py` does not exist

3. **No CWRU data**: Task description mentioned CWRU but only USC-HAD exists

### Non-Blocking Preparations Complete
- MHEALTH parser: ✓ (`swarm_sense/datasets/parsers/mhealth.py`)
- MHEALTH data access: ✓ (10 subjects, 12 activity classes)
- MHEALTH config: ✓ (`phase4_12_mhealth_realdata.yaml`)
- PAMAP2 parser: ✓ (8 subjects, 12 activity classes, 27 channels)

---

## 5. Phase 4.13 Validation Architecture

```
Phase 4.13 Cross-Dataset Validation
├── MHEALTH Validation
│   ├── Config: phase4_12_mhealth_realdata.yaml
│   ├── Parser: MHEALTHParser
│   └── Train on: PAMAP2 → Validate on: MHEALTH
│
└── USC-HAD Validation (BLOCKED pending scipy)
    ├── Parser: NOT IMPLEMENTED
    └── Train on: PAMAP2 → Validate on: USC-HAD
```

---

## 6. Configuration Files

### MHEALTH Config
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
train_subjects: [1, 2, 3, 4, 5, 6, 7, 8]
val_subjects: [9]
test_subjects: [10]
```

---

## 7. Next Steps for Phase 4.13

1. **Install scipy** in conda environment for `.mat` file support
2. **Implement USC-HAD parser** in `swarm_sense/datasets/parsers/usc_had.py`
3. **Create USC-HAD config** in `swarm_sense/experiments/configs/`
4. **Run MHEALTH validation** (non-blocking, can proceed immediately)
5. **Run USC-HAD validation** (after parser + scipy are ready)
6. **Document cross-dataset generalization metrics** (accuracy, F1 per dataset)