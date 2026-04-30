# Phase 2.18 MHEALTH Format Audit

**Date**: 2026-04-28
**Auditor**: mhealth-format-auditor
**Dataset Path**: `/home/appuser/projects/swarm_research/datasets/MHEALTH/`

---

## Dataset Location

**Search attempts:**
- `/home/appuser/projects/swarm_research/datasets/MHEALTH/` - FOUND
- `/tmp/mhealth*` - not found
- Other locations searched via initial find commands

**Working path**: `/home/appuser/projects/swarm_research/datasets/MHEALTH/MHEALTHDATASET/`

**Directory structure:**
```
datasets/MHEALTH/
├── mhealth+dataset.zip         (75.6 MB, original download)
└── MHEALTHDATASET/
    ├── README.txt              (documentation)
    ├── mHealth_subject1.log   (161,280 lines)
    ├── mHealth_subject2.log    (130,561 lines)
    ├── mHealth_subject3.log    (122,112 lines)
    ├── mHealth_subject4.log    (116,736 lines)
    ├── mHealth_subject5.log    (119,808 lines)
    ├── mHealth_subject6.log    (98,304 lines)
    ├── mHealth_subject7.log    (104,448 lines)
    ├── mHealth_subject8.log    (129,024 lines)
    ├── mHealth_subject9.log    (135,168 lines)
    └── mHealth_subject10.log   (98,304 lines)
```

**Total**: 10 subjects, ~1.22M lines of data across all files.

---

## File Format

- **Extension**: `.log` (text file)
- **Delimiter**: Tab character (`\t`)
- **Header row**: No header - data starts immediately at line 1
- **Encoding**: ASCII, tab-separated values

---

## Column Structure

**24 columns total** (verified by parsing first 5 rows of subject1.log):

| Column | Content | Unit | Sensor Location |
|--------|----------|------|-----------------|
| 1 | Acceleration X | m/s^2 | Chest |
| 2 | Acceleration Y | m/s^2 | Chest |
| 3 | Acceleration Z | m/s^2 | Chest |
| 4 | ECG Lead 1 | mV | Chest |
| 5 | ECG Lead 2 | mV | Chest |
| 6 | Acceleration X | m/s^2 | Left Ankle |
| 7 | Acceleration Y | m/s^2 | Left Ankle |
| 8 | Acceleration Z | m/s^2 | Left Ankle |
| 9 | Gyro X | deg/s | Left Ankle |
| 10 | Gyro Y | deg/s | Left Ankle |
| 11 | Gyro Z | deg/s | Left Ankle |
| 12 | Mag X | local | Left Ankle |
| 13 | Mag Y | local | Left Ankle |
| 14 | Mag Z | local | Left Ankle |
| 15 | Acceleration X | m/s^2 | Right Lower Arm |
| 16 | Acceleration Y | m/s^2 | Right Lower Arm |
| 17 | Acceleration Z | m/s^2 | Right Lower Arm |
| 18 | Gyro X | deg/s | Right Lower Arm |
| 19 | Gyro Y | deg/s | Right Lower Arm |
| 20 | Gyro Z | deg/s | Right Lower Arm |
| 21 | Mag X | local | Right Lower Arm |
| 22 | Mag Y | local | Right Lower Arm |
| 23 | Mag Z | local | Right Lower Arm |
| 24 | Label | integer | Activity |

**Sensor mapping by body location:**
- **Chest**: Columns 1-5 (accel 3D + ECG 2D)
- **Left Ankle**: Columns 6-14 (accel 3D + gyro 3D + mag 3D)
- **Right Lower Arm**: Columns 15-23 (accel 3D + gyro 3D + mag 3D)

**Activity label column**: Column 24 (0-indexed: last column)

---

## Activity Labels

**Full label list** (from README.txt):

| ID | Label | Duration/Reps |
|----|-------|---------------|
| 0 | Null class (no activity) | N/A |
| 1 | Standing still | 1 min |
| 2 | Sitting and relaxing | 1 min |
| 3 | Lying down | 1 min |
| 4 | Walking | 1 min |
| 5 | Climbing stairs | 1 min |
| 6 | Waist bends forward | 20x |
| 7 | Frontal elevation of arms | 20x |
| 8 | Knees bending (crouching) | 20x |
| 9 | Cycling | 1 min |
| 10 | Jogging | 1 min |
| 11 | Running | 1 min |
| 12 | Jump front & back | 20x |

**Verified activity distribution** (subject1.log):
- Label 0: 126,105 samples (78.2% - null/transient)
- Label 1-12: 3,072-3,379 samples each (~2.2% each)
- Total non-null: 35,175 samples (21.8%)

**Note**: Like PAMAP2, the null class (0) dominates the data. Subject1 shows ~78% null class.

---

## Sensor Configuration

- **Sampling rate**: 50 Hz
- **Sensors per location**: 3 types (accelerometer, gyroscope, magnetometer)
- **Channels per sensor type**: 3 (X, Y, Z axes)

**Units:**
- Acceleration: m/s^2
- Gyroscope: deg/s
- Magnetometer: local units (device-dependent)
- ECG: mV

**Sensor placement** (from README):
- Chest: Shimmer2 sensor with 2-lead ECG
- Left ankle: Shimmer2 sensor
- Right lower arm: Shimmer2 sensor

---

## Comparison with PAMAP2

| Aspect | PAMAP2 | MHEALTH |
|--------|--------|---------|
| File extension | `.dat` | `.log` |
| Delimiter | Whitespace | Tab |
| Header row | No | No |
| Total columns | 54 | 24 |
| Sampling rate | 100 Hz | 50 Hz |
| Subjects | 9 | 10 |
| Activity classes | 24 (IDs 0-24) | 13 (IDs 0-12) |
| Null class (ID 0) | Yes (~33%) | Yes (~78%) |
| Heart rate column | Yes (col 2) | No (ECG instead) |
| Sensor locations | Hand, Chest, Ankle | Chest, Left Ankle, Right Lower Arm |
| ECG | No | Yes (2 leads) |
| Magnetometer | Yes | Yes |

**Similarities:**
- Both use tab/whitespace delimiters without headers
- Both have null class (ID 0) requiring filtering
- Both use Shimmer2 sensors with accelerometer, gyroscope, magnetometer
- Both collect similar human activity recognition activities
- Both have continuous time-series data requiring windowing

**Differences:**
- MHEALTH has 10 subjects vs PAMAP2's 9
- MHEALTH has 50 Hz vs PAMAP2's 100 Hz
- MHEALTH has 24 columns vs PAMAP2's 54 columns
- MHEALTH sensors on chest, ankle, wrist vs PAMAP2's hand, chest, ankle
- MHEALTH has ECG leads (chest) vs PAMAP2's heart rate monitor
- MHEALTH activity IDs 1-12 map to different activities than PAMAP2 IDs 1-12
- MHEALTH null class is ~78% vs PAMAP2's ~33%

---

## Preprocessing Notes

### Expected Challenges

1. **High null class ratio**: ~78% of data is label 0 (subject1). Requires aggressive filtering.

2. **No timestamp column**: Unlike PAMAP2 which has explicit timestamp, MHEALTH files have no timestamp column. Time must be inferred from sampling rate (50 Hz) and row position.

3. **Tab delimiter**: Must use tab-aware parsing, not space-splitting.

4. **Sensor placement differences**: When aligning with PAMAP2 for multi-dataset training, wrist (right lower arm) of MHEALTH must map to hand/wrist of PAMAP2.

5. **Activity label mapping**: MHEALTH activities 1-12 do NOT align with PAMAP2 activities 1-12. Must use separate label registries.

### NaN Handling

- **Occurrence**: Only 10 NaN values found in entire subject1.log file
- **Strategy**: Replace string "NaN" with np.nan during parsing. Given rarity, imputation or interpolation should be straightforward.

### Split Strategy

- **Subject-wise split**: Leave-one-subject-out validation across 10 subjects
- **Windowing**: 50 Hz sampling means 50 samples/second. For 1-second windows: 50 samples with 50% overlap = 25 sample stride.
- **Filtered data**: After removing label 0, expect ~35K samples per subject for windowing.

---

## Document History

- 2026-04-28: Created initial audit from MHEALTH dataset. Verified 24-column format, 10 subjects, 12 activity classes + null class, 50 Hz sampling rate, tab delimiter, activity label distribution.
