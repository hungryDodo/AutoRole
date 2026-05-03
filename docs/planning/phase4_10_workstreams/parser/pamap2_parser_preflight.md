# PAMAP2 Parser Preflight

## Dataset Location
- **Path**: `/home/appuser/projects/swarm_research/datasets/PAMAP2/PAMAP2_Dataset`
- **Layout**: `Protocol/subject101-104.dat`, `Optional/subject105-109.dat`
- **Files**: 9 subjects total (Protocol: 101-104, Optional: 105-109)
- **Source**: UCI PAMAP2 Physical Activity Monitoring dataset

## Blocking Issue

**Read-only filesystem**: The datasets mount `/home/appuser/projects/swarm_research/datasets` is mounted read-only (`ext4, ro`).
PAMAP2 `.dat` files have mode `0600` (owner read-write only), owned by uid 1009/gid 1009 (unrelated user).
The current process runs as uid 1000/gid 1000 (appuser).

**Impact**: `PAMAP2Parser` cannot read any `.dat` files from the mounted dataset directory.
All 9 subject files are inaccessible.

**Workaround required**: Data must be copied to a writable location, or permissions adjusted
outside the read-only mount scope (not possible from within this environment).

## Parser Capabilities Verified (code review)

| Capability | Status | Notes |
|------------|--------|-------|
| `data_dir` parameter | OK | Passed to `PAMAP2Parser(data_dir=...)` |
| `AUTOROLE_DATA_ROOT` env var fallback | OK | `resolve_data_root()` checks env var when `data_dir` is None |
| subject list filtering | OK | `subjects=[101, 102, 103]` filters per-subject |
| positions: hand/chest/ankle | OK | All 3 loaded as 27-channel unified view |
| `target_fs=50` | OK | `resample` from 100Hz to 50Hz in `load()` |
| `window_size=100` | OK | Maps to 2s at 50Hz |
| `stride=50` | OK | Maps to 1s at 50Hz |
| label 0/other filtering | OK | `filter_activities=True` removes activityId==0 |
| 12-class activity set | OK | PAMAP2_LABEL_MAP has IDs 1-12 → registry 0-11 |
| zscore normalization | OK | Per-channel mean/std normalization in `load()` |
| subject-disjoint split | OK | `split_mode="subject_disjoint"` sets train/test by subject % 10 |

## Expected Output (when data is accessible)

```
X shape:           (N_windows, 100, 27)  float32
y shape:           (N_windows,)          int64
train windows:     ~7 subjects × (~3-7 windows/subject) ≈ 300-600
test windows:      1-2 subjects × same ≈ 50-150
NaN count:         Expected (raw PAMAP2 has NaN for sensor gaps)
Channels:          27 (hand×9 + chest×9 + ankle×9)
```

## Verification Command (once data is accessible)

```bash
AUTOROLE_DATA_ROOT=/home/appuser/projects/swarm_research/datasets \
python3 -c "
from swarm_sense.datasets.parsers.pamap2 import PAMAP2Parser
import numpy as np

parser = PAMAP2Parser()
windowed = parser.load(
    subjects=[101, 102, 103, 104, 105, 106, 107, 108, 109],
    window_sec=2.0,
    stride_sec=1.0,
    normalize='zscore',
    target_fs=50,
)
print('X shape:', windowed['X'].shape)
for split in ['train', 'test', 'val']:
    print(f'{split}:', (windowed['split'] == split).sum())
print('Label dist:', {int(l): int(c) for l, c in np.ndenumerate(np.bincount(windowed['y']))})
print('NaN:', np.isnan(windowed['X']).sum())
"
```

## Config File

Created: `swarm_sense/experiments/configs/phase4_10_pamap2_realdata.yaml`

```yaml
dataset: pamap2
data_root_env: AUTOROLE_DATA_ROOT
data_dir: ${AUTOROLE_DATA_ROOT}/PAMAP2_Dataset
positions: [hand, chest, ankle]
target_fs: 50
window_size: 100
stride: 50
num_classes: 12
normalize: zscore
split_mode: subject_disjoint
train_subjects: [101, 102, 103, 104, 105, 106, 107]
test_subjects: [108]
val_subjects: [109]
class_weight: balanced
```

## Resolution Path

1. Copy PAMAP2 files to a user-writable directory:
   ```bash
   cp -r /home/appuser/projects/swarm_research/datasets/PAMAP2 /tmp/pamap2_copy
   chmod 644 /tmp/pamap2_copy/PAMAP2_Dataset/Protocol/*.dat
   chmod 644 /tmp/pamap2_copy/PAMAP2_Dataset/Optional/*.dat
   AUTOROLE_DATA_ROOT=/tmp/pamap2_copy python3 -c "from swarm_sense.datasets.parsers.pamap2 import PAMAP2Parser; ..."
   ```
2. Or request dataset administrator to fix permissions or move to writable mount.
