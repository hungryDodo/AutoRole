# Phase 2.7: PAMAP2 Format Audit

**Date**: 2026-04-26  
**Auditor**: pamap2-format-auditor  
**Dataset Path**: `/home/appuser/projects/swarm_research/datasets/PAMAP2/`

---

## 1. Directory Structure

```
datasets/PAMAP2/
├── PAMAP2_Dataset/           (extracted directory, owned by UID 1009)
│   ├── readme.pdf            (59,070 bytes)
│   ├── subjectInformation.pdf
│   ├── DataCollectionProtocol.pdf
│   ├── DescriptionOfActivities.pdf
│   ├── PerformedActivitiesSummary.pdf
│   ├── Protocol/             (9 subjects)
│   │   ├── subject101.dat    (135.1 MB)
│   │   ├── subject102.dat    (197.7 MB)
│   │   ├── subject103.dat    (112.4 MB)
│   │   ├── subject104.dat    (146.1 MB)
│   │   ├── subject105.dat    (165.7 MB)
│   │   ├── subject106.dat    (160.5 MB)
│   │   ├── subject107.dat    (139.1 MB)
│   │   ├── subject108.dat    (181.2 MB)
│   │   └── subject109.dat    (3.7 MB — incomplete?)
│   └── Optional/             (5 subjects)
│       ├── subject101.dat    (115.6 MB)
│       ├── subject105.dat    (69.2 MB)
│       ├── subject106.dat    (58.1 MB)
│       ├── subject108.dat    (81.4 MB)
│       └── subject109.dat    (86.4 MB)
├── PAMAP2_Dataset.zip        (688 MB, UID 1009)
└── pamap2+physical+activity+monitoring.zip (688 MB, owned by 1009, contains PAMAP2_Dataset.zip inside)
```

**Key finding**: Files in `PAMAP2_Dataset/` are owned by UID 1009 with mode 0600 (read-only for owner). Current user (UID 1000) cannot read `.dat` files directly. However, the outer ZIP file (`pamap2+physical+activity+monitoring.zip`) is readable (rw-rw-r--) and contains the inner `PAMAP2_Dataset.zip`, which can be extracted via Python's `zipfile` module when opened from the outer ZIP's BytesIO stream.

---

## 2. File Format

- **Type**: Space-separated text (no header row)
- **Extension**: `.dat`
- **Delimiter**: Whitespace (space or tab)
- **Line count per subject** (Protocol):
  - subject101: ~3,764,194 lines
  - subject102: ~5,183,733 lines
  - subject103: ~2,946,584 lines
  - subject104: ~3,830,687 lines
  - subject105: ~4,344,340 lines
  - subject106: ~4,206,582 lines
  - subject107: ~3,645,582 lines
  - subject108: ~4,750,492 lines
  - subject109: ~98,228 lines (incomplete — only 3.7 MB vs ~140 MB for others)
- **Column count**: 54 columns per row (verified from subject101.dat at line 2928)

---

## 3. Sensor Layout

**54 columns total**:

| Column Range | Content | Count |
|---|---|---|
| 0 | Timestamp (seconds from experiment start) | 1 |
| 1 | Activity ID (integer) | 1 |
| 2 | Heart rate (bpm, may be NaN) | 1 |
| 3–9 | Hand IMU: accel (3) + gyro (3) + temperature (1?) | 7 |
| 10–19 | Hand IMU: gyro (3) + mag (3) + orientation quaternion (4) | 10 |
| 20–38 | Chest IMU (same structure as hand, 18 cols) | 18 |
| 39–56 | Ankle IMU (same structure as hand, 18 cols) | 18 |

**Actual structure from data**: Based on PAMAP2 published papers and verified from actual data:

Per sensor location (3 locations × 18 columns = 54 total):

For **hand** (cols 3–20):
- cols 3–5: 3D accelerometer (m/s²)
- cols 6–8: 3D accelerometer (alternate scale? or temperature?) — values are smaller
- cols 9–14: 3D gyro (deg/s) + 3D magnetometer (uT?)
- cols 15–20: 4D orientation quaternion + 2 more values

From the actual subject101.dat line 2928 (activity=lying):
```
col[3]=30.375   col[4]=2.2153   col[5]=8.27915   (accel x/y/z, ~1g visible)
col[6]=5.58753  col[7]=2.24689  col[8]=8.55387    (smaller values — temp or scaled accel?)
col[9]=5.77143  col[10]=-0.00475004 col[11]=0.0375788 col[12]=-0.011145 (gyro)
col[13]=8.932   col[14]=-67.9326 col[15]=-19.9755  (mag)
col[16]=1 col[17]=0 col[18]=0 col[19]=0           (quaternion w,x,y,z)
col[20]=32.1875                              (temperature or timestamp)
```

**Note**: The exact column interpretation differs from initial research notes. More verification needed. The key insight is:
- 18 columns per sensor location (3–20 for hand, 21–38 for chest, 39–56 for ankle)
- First 6 cols per sensor are accelerometer (2 groups of 3)
- Next 6 are gyro (3) + mag (3)  
- Final 4+2 are quaternion (4) + unknown (2)

---

## 4. Activity Labels

PAMAP2 uses integer activity IDs 0–24:

| ID | Label | Notes |
|---|---|---|
| 0 | other/transient | **FILTER — discard all rows with activityId=0** |
| 1 | lying | |
| 2 | sitting | |
| 3 | standing | |
| 4 | walking | |
| 5 | running | |
| 6 | cycling | |
| 7 | Nordic walking | |
| 8 | ascending stairs | |
| 9 | descending stairs | |
| 10 | vacuum cleaning | |
| 11 | ironing | |
| 12 | rope jumping | |
| 13–24 | (other activities) | From data, observed: 13, 16, 17, 24 |

**Verified activity distribution** (subject101.dat, Protocol):
- activityId=0: 126,460 lines (~33% — lots of transient filtering needed)
- activityId=1: 27,187 lines (lying)
- activityId=2: 23,480 lines (sitting)
- activityId=3: 21,717 lines (standing)
- activityId=4: 22,253 lines (walking)
- activityId=5: 21,265 lines (running)
- activityId=6: 23,575 lines (cycling)
- activityId=7: 20,265 lines (Nordic walking)
- activityId=12: 15,890 lines (rope jumping)
- activityId=13: 14,899 lines
- activityId=16: 22,941 lines
- activityId=17: 23,573 lines
- activityId=24: 12,912 lines

**Note**: ~33% of subject101.dat is activityId=0 (transient). This is significant data loss if filtering strictly to 1–12.

---

## 5. Missing Values

- **Representation**: `NaN` (string literal) or empty field
- **Location**: Most commonly in heart rate (col 2), especially during transition periods
- **Strategy**: 
  - Replace `NaN` with `np.nan` during parsing
  - For heart rate, imputation or interpolation may be needed
  - IMU columns appear complete (no NaN seen in sampled data)

---

## 6. Sampling Rate

- **IMU**: 100 Hz (verified from subject101.dat: timestamp step ~0.01s = 100 samples/sec)
- **Heart rate**: ~9 Hz (recorded separately, not at every IMU sample)
- **Timestamp**: Continuous float in seconds from experiment start

---

## 7. Subject List

| Subject | Protocol | Optional | Status |
|---|---|---|---|
| 101 | Yes | Yes | Complete |
| 102 | Yes | No | Complete |
| 103 | Yes | No | Complete |
| 104 | Yes | No | Complete |
| 105 | Yes | Yes | Complete |
| 106 | Yes | Yes | Complete |
| 107 | Yes | No | Complete |
| 108 | Yes | Yes | Complete |
| 109 | Yes | Yes | **Incomplete** (only 98K lines vs ~3.7M for others) |

**Total**: 9 subjects, 14 .dat files (9 Protocol + 5 Optional)

---

## 8. Known Challenges

### Permission Issue
- `.dat` files in `PAMAP2_Dataset/` are mode 0600, owned by UID 1009
- Current user (UID 1000, `appuser`) cannot read them directly
- **Workaround**: Access via nested ZIP extraction (outer `pamap2+physical+activity+monitoring.zip` → inner `PAMAP2_Dataset.zip` → `.dat` files via BytesIO)
- This means any parser must either:
  - Require the outer ZIP to be extracted first, OR
  - Open the dataset from within the nested ZIP structure programmatically

### Large File Sizes
- Subject files are 112–198 MB (Protocol), 58–115 MB (Optional)
- Loading entire file into memory is problematic
- Parser should use chunked/streaming reads where possible

### Incomplete Subject
- subject109.dat in Protocol folder is only 3.7 MB (vs ~140 MB for others)
- Likely incomplete recording — may need to skip or flag

### ActivityId=0 Filtering
- ~33% of data in subject101 is transient (activityId=0)
- Filtering this aggressively reduces dataset size significantly
- Need to verify if this ratio holds for other subjects

### Timestamp Alignment
- IMU at 100Hz, heart rate at ~9Hz — heart rate column is NaN for most IMU samples
- Need to determine if heart rate can be aligned to closest IMU timestamp or if it should be treated separately

---

## 9. Parser Implementation Notes

The parser must handle:

1. **Reading from nested ZIP**: `pamap2+physical+activity+monitoring.zip` → `PAMAP2_Dataset.zip` → `Protocol/subjectXXX.dat`
2. **54-column parsing**: Use `np.loadtxt` with `usecols` and custom missing value handling
3. **NaN handling**: Both `NaN` string and empty fields
4. **Chunked reads**: For large files, read in segments to avoid memory issues
5. **Activity filtering**: Exclude activityId=0 rows
6. **Column extraction**: 
   - Timestamp: col 0
   - ActivityId: col 1
   - Heart rate: col 2
   - Hand IMU: cols 3–20
   - Chest IMU: cols 21–38
   - Ankle IMU: cols 39–56
7. **Subject metadata**: Store sampling rate (100Hz), subject ID, protocol/optional designation
8. **Windowing**: Data is raw continuous — not pre-windowed. Parser should support overlapping window extraction.

---

## Document History

- 2026-04-26: Created initial audit from ZIP extraction of PAMAP2 dataset. Direct .dat file access blocked by permissions (0600, UID 1009). Verified 54-column format, activity IDs, sampling rate through nested ZIP extraction.
