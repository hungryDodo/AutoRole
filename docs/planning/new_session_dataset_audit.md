# New Session Dataset Audit

**Date:** 2026-05-03
**Session:** Container startup validation

---

## Dataset Root Locations

### AUTOROLE_DATA_ROOT
```
AUTOROLE_DATA_ROOT=/home/appuser/projects/datasets
```
This is correctly set to the read-only datasets mount.

---

## PAMAP2 Dataset

### Location
```
/home/appuser/projects/datasets/PAMAP2/
├── PAMAP2_Dataset/
│   ├── Protocol/    (9 subjects: 101-108, 109 optional)
│   └── Optional/    (5 subjects: 101, 105-108)
│   ├── readme.pdf
│   ├── DescriptionOfActivities.pdf
│   └── ...
└── pamap2+physical+activity+monitoring.zip
```

### Subject Files Found
```
Protocol/subject101.dat  (141MB)
Protocol/subject102.dat  (207MB)
Protocol/subject103.dat  (117MB)
Protocol/subject104.dat  (153MB)
Protocol/subject105.dat  (166MB)
Protocol/subject106.dat  (161MB)
Protocol/subject107.dat  (140MB)
Protocol/subject108.dat  (182MB)
Protocol/subject109.dat  (3.8MB - optional)
Optional/subject101.dat
Optional/subject105.dat
Optional/subject106.dat
Optional/subject108.dat
Optional/subject109.dat
```

**9 protocol subjects + 5 optional = 14 total subject files available.**

### PAMAP2 File Permissions
```
-rw------- 1 appuser appuser 141698539 Jan 10  2012 Protocol/subject101.dat
```
Mode `0600` (owner read-write only), owned by `appuser:appuser` (UID/GID 1009).

### PAMAP2 Read Test
```python
with open('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/subject101.dat', 'r') as f:
    line = f.readline()
# Read OK, first 100 chars: '8.38 0 104 30 2.37223 8.60074 3.51048...'
```
**PAMAP2 is READABLE.** The files are owned by `appuser:appuser` (UID 1009) matching the current container user UID, so the mode-0600 restriction still allows the owner to read.

### Read Test Verification
```
$ touch /home/appuser/projects/datasets/.handoff_write_test
touch: cannot touch '/home/appuser/projects/datasets/.handoff_write_test': Read-only file system
datasets read-only OK (write blocked by mount)
```
The datasets mount is read-only, which correctly prevents any writes.

---

## MHEALTH Dataset

### Location
```
/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET/
```

### Files
```
-rw-rw-r-- 1 appuser appuser     5197 Oct 13  2014 README.txt
-rw-rw-r-- 1 appuser appuser 30019680 Jun 27  2014 mHealth_subject1.log
-rw-rw-r-- 1 appuser appuser 18500501 Jun 27  2014 mHealth_subject10.log
-rw-rw-r-- 1 appuser appuser 24446574 Jun 27  2014 mHealth_subject2.log
-rw-rw-r-- 1 appuser appuser 22788438 Jun 27  2014 mHealth_subject3.log
-rw-rw-r-- 1 appuser appuser 21833916 Jun 27  2014 mHealth_subject4.log
-rw-rw-r-- 1 appuser appuser 22285024 Jun 27  2014 mHealth_subject5.log
-rw-rw-r-- 1 appuser appuser 18243582 Jun 27  2014 mHealth_subject6.log
-rw-rw-r-- 1 appuser appuser 19460454 Jun 27  2014 mHealth_subject7.log
-rw-rw-r-- 1 appuser appuser 24087426 Jun 27  2014 mHealth_subject8.log
-rw-rw-r-- 1 appuser appuser 25148835 Jun 27  2014 mHealth_subject9.log
```

**10 subjects available.** Mode `0644` (world-readable), owned by `appuser:appuser`.

### MHEALTH Format
`.log` format files (text-based sensor logs, not `.mat` format).
Size range: 18-30MB per subject.

---

## CWRU Dataset

Found at:
```
/home/appuser/projects/datasets/USC_HAD/USC-HAD/Subject14/
```
`.mat` format files (MATLAB format).
**USC-HAD dataset is present**, not CWRU (Case Western Reserve University).

### USC-HAD Sample Files
```
Subject14/a2t5.mat
Subject14/a1t4.mat
Subject14/a9t5.mat
... (60 files per subject, 12 activities × 5 trials)
```

---

## Other Datasets Available

| Dataset | Location | Format | Status |
|---------|----------|--------|--------|
| PAMAP2 | `/home/appuser/projects/datasets/PAMAP2/` | `.dat` | READABLE (appuser owner) |
| MHEALTH | `/home/appuser/projects/datasets/MHEALTH/` | `.log` | READABLE (0644, world-readable) |
| USC-HAD | `/home/appuser/projects/datasets/USC_HAD/` | `.mat` | READABLE |

---

## Answers to Key Questions

### 1. Is PAMAP2 findable?
**YES.** Located at `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/`.

### 2. PAMAP2 under which root?
Under `/home/appuser/projects/datasets` (the `AUTOROLE_DATA_ROOT` mount).

### 3. Are subject101-109 available?
**YES.** Protocol directory has subjects 101-108 (9 subjects), plus 109 in Optional directory.

### 4. Is MHEALTH findable?
**YES.** Located at `/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET/`.

### 5. Is CWRU findable?
**NO.** Only USC-HAD (similar university dataset) found at `/home/appuser/projects/datasets/USC_HAD/`.

### 6. Are data dirs read-only but readable?
**YES.** The mount enforces `ro` (read-only), and all datasets are readable.

### 7. Recommended AUTOROLE_DATA_ROOT value?
**`/home/appuser/projects/datasets`** — this is the current and correct value.

---

## Dataset Choice for Phase 4.10

### PAMAP2 (Original Target)
- **Status**: READABLE — files owned by appuser:appuser (UID 1009), current user is appuser (UID 1009)
- **Format**: `.dat` text format with sensor readings
- **Subjects**: 9 protocol + 1 optional = 10 main subjects
- **Note**: The P0 blocker from previous audit was UID mismatch (container UID 1000 vs file owner UID 1009). **This is now resolved** since the container runs as UID 1009.

### MHEALTH (Alternative)
- **Status**: READABLE — mode 0644, world-readable
- **Format**: `.log` text format
- **Subjects**: 10 subjects
- **Advantage**: Explicitly world-readable, no UID concerns
- **Disadvantage**: Different format, requires parser adaptation

### Recommendation
**PAMAP2 is viable for Phase 4.10** given the UID alignment (both container and files owned by UID 1009). The previous blocker analysis was correct for a UID-1000 container but does not apply to this container (UID 1009). MHEALTH remains a fallback if PAMAP2 parsing encounters issues.
