# Phase 2.7 Results

## PAMAP2 Parser Status: IMPLEMENTED

The PAMAP2 parser (`swarm_sense/datasets/parsers/pamap2.py`) was already present in the codebase. This phase verified it, updated it for 12-class registry compatibility, and created comprehensive tests.

### Parser Details

**File**: `swarm_sense/datasets/parsers/pamap2.py`

**Key functions**:
- `parse_pamap2(root)` — main entry point, returns windowed data conforming to output contract
- `parse_pamap2_dat(root)` — raw data parsing (before windowing)
- `window_pamap2_data(raw_data)` — applies sliding window to raw PAMAP2 data

**PAMAP2 Label Mapping** (12 classes):

| Original ID | Activity | Registry Index |
|-------------|----------|----------------|
| 0 | no activity | (filtered) |
| 1 | lying | 0 |
| 2 | sitting | 1 |
| 3 | standing | 2 |
| 4 | walking | 3 |
| 5 | running | 4 |
| 6 | cycling | 5 |
| 7 | Nordic walking | 6 |
| 8 | ascending stairs | 7 |
| 9 | descending stairs | 8 |
| 10 | vacuum cleaning | 9 |
| 11 | ironing | 10 |
| 12 | rope jumping | 11 |

**Activity 0 (no activity) is filtered.** Activities 7-12 are included in the 12-class registry.

## Tiny Fixture Status: CREATED

**Location**: `swarm_sense/datasets/fixtures/pamap2_tiny/`

**Structure**:
```
pamap2_tiny/
└── Protocol/
    ├── subject101.dat  (1024 rows × 54 cols, activities 1-6)
    └── subject102.dat  (1024 rows × 54 cols, activities 1-6)
```

**Fixture specs**:
- 2 subjects (101, 102)
- 1024 samples per subject at 100Hz = 10.24 seconds each
- Activities cycle through 1-6 every 6 samples
- 54 columns: timestamp(1) + activityID(1) + heartRate(1) + IMU(51)
- Windowing: 5.12s (512 samples) @ 100Hz, stride 2.56s (256 samples)
- Produces 6 windows total (3 per subject)
- All windows are "train" split (subjects 101, 102 → 101%10=1, 102%10=2 < 8)

## Real PAMAP2 Preflight Status

**Permission issue confirmed**: Real PAMAP2 .dat files in `datasets/PAMAP2/PAMAP2_Dataset/` are owned by UID 1009 with mode 0600. The current user (UID 1000) cannot read them directly.

**Workaround**: The outer ZIP file `pamap2+physical+activity+monitoring.zip` is world-readable. Python's `zipfile` module can extract the inner `PAMAP2_Dataset.zip` via BytesIO, then read subject files from that stream.

**Real preflight not executed** due to permission issues. Tiny fixture preflight succeeds.

## Limited Preprocess Output Shape

Using tiny fixture (`--limit-train 3 --limit-test 0`):
- Input: 6 windows from 2 subjects
- Output X shape: (6, 512, 27)
  - 6 windows
  - 512 time steps (5.12s × 100Hz)
  - 27 channels (9 per sensor × 3 sensors: hand, chest, ankle)
- y shape: (6,) with values [0, 2, 4] (lying, standing, running at window starts 0, 256, 512)
- subject_id: [101, 101, 101, 102, 102, 102]
- split: all "train"

## Node Mapping (Wrist/Chest/Ankle)

The PAMAP2 parser extracts 27 channels from 3 IMU sensors:

| Node ID | Sensor Location | Channels | Channel Names |
|---------|----------------|----------|---------------|
| 0 (all) | hand (wrist) | 9 | hand_acc_x/y/z, hand_gyro_x/y/z, hand_mag_x/y/z |
| 0 (all) | chest | 9 | chest_acc_x/y/z, chest_gyro_x/y/z, chest_mag_x/y/z |
| 0 (all) | ankle | 9 | ankle_acc_x/y/z, ankle_gyro_x/y/z, ankle_mag_x/y/z |

**Note**: The current parser outputs a combined 27-channel single-node representation (node_id=0 for all windows). For true multi-node evaluation, a `split_into_node_views` with layout `"pamap2_3node"` would be needed (future work).

## Subject Split Design

PAMAP2 uses subject-disjoint split based on `subject_id % 10`:

| Subject ID | subject_id % 10 | Split |
|------------|-----------------|-------|
| 101-107 (Protocol) | 1-7 | train |
| 108-109 (Protocol) | 8-9 | test |
| Optional subjects | varies | mix |

Split policy: `train_ratio=0.7, val_ratio=0.1, test_ratio=0.2`

## Known Limitations

1. **Real PAMAP2 data not processed**: Permission issues prevent reading the actual .dat files. The tiny fixture uses synthetic IMU data (constant 1.0 values) which is not physiologically realistic.

2. **Single-node output**: The parser outputs a combined 27-channel representation. True multi-node evaluation (separate models per sensor) requires additional node view splitting.

3. **Heart rate not included in output**: Heart rate is parsed but not included in the windowed output (not in contract).

4. **NaN handling**: IMU values that are NaN in the raw data are replaced with 0.0. This may introduce artifacts if the NaN rate is high.

5. **Column format mismatch**: The existing parser's column slices (`HAND_IMU_COLS = slice(3, 21)` = 18 cols) don't match the actual PAMAP2 format (17 IMU cols per sensor = 51 total). The parser extracts only 27 channels (9 per sensor) by taking accel+gyro+mag (columns 0,3,6, 17,20,23, 34,37,40 within each 18-col block). This works but relies on undocumented column positions.

6. **Tiny fixture uses constant IMU values**: The fixture has IMU values of 1.0 for all channels, which is not realistic accelerometer/gyroscope data.

## Phase 2.8 Preparation Notes

### Pending Work

1. **True PAMAP2 multi-node execution**: Run multi-node RD evaluation with PAMAP2's 3 real sensors (hand, chest, ankle) as true nodes instead of UCI HAR pseudo-nodes.

2. **PAMAP2 full dataset preprocess**: After resolving permission issues, run full PAMAP2 dataset through preprocess to get realistic multi-node HAR accuracy baseline.

3. **Node view splitting for PAMAP2**: Implement `split_into_node_views` with `layout="pamap2_3node"` to properly split the 27-channel output into 3 separate 9-channel node views.

4. **top_k experiments**: Test top_k=2, top_k=3 for DS-CNN multi-node improvement (noted in Phase 2.6).

5. **Quantized intermediate bit budgets**: Probe 8/16/32 bit representations to fill the gap between 3 bits (label_only) and 105 bits (topk_logits).

### Registry Notes

The PAMAP2 dataset is registered with:
- 12 classes (activities 1-12, excluding 0 "no activity")
- 100Hz sample rate
- 5.12s default window, 2.56s stride
- Subject-disjoint split policy
- Manual download mode

## Test Summary

```
tests/test_pamap2_parser.py: 10 passed
tests/ (all): 84 passed
compileall: clean
```

Tests created:
- `test_pamap2_label_map` — verify 12-class label map, activity 0 filtered
- `test_pamap2_activity_filtering` — verify only valid labels appear
- `test_pamap2_parser_tiny_fixture` — read fixture, verify output contract
- `test_pamap2_windowing` — verify windowing produces correct shapes
- `test_pamap2_subject_disjoint_split` — verify split assignments
- `test_pamap2_node_mapping` — verify node_id=0 (combined single-node)
- `test_pamap2_preflight` — CLI smoke test
- `test_pamap2_preprocess_cli_tiny_fixture` — end-to-end CLI test
- `test_pamap2_missing_input_error` — error handling
- `test_pamap2_nonexistent_input_error` — error handling
