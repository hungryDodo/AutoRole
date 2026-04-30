# SwarmSense Dataset Pipeline (Phase 1)

**What this is**: Phase 1 dataset registry, parsers, synthetic generation, and preprocess CLI.

**NOT responsible for**: Model training (see `swarm_sense/experiments/`), firmware (see `swarm_sense/firmware/`), or experiment configs (see `swarm_sense/experiments/configs/`).

## Quick Start

### Synthetic (no fixtures needed)

```bash
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn
```

### UCI HAR tiny fixture (no download)

```bash
python -m swarm_sense.datasets.preprocess --dataset uci_har \
    --input swarm_sense/datasets/fixtures/uci_har_tiny --out /tmp/uci
```

### WISDM tiny fixture (no download)

```bash
python -m swarm_sense.datasets.preprocess --dataset wisdm \
    --input swarm_sense/datasets/fixtures/wisdm_tiny --out /tmp/wisdm
```

### PAMAP2 tiny fixture (no download)

```bash
python -m swarm_sense.datasets.preprocess --dataset pamap2 \
    --input swarm_sense/datasets/fixtures/pamap2_tiny --out /tmp/pamap2
```

### Dry-run download plan

```bash
python -m swarm_sense.datasets.download --dataset uci_har --out /tmp/dl --dry-run
```

## Output Format

NPZ file + metadata JSON with required fields:

| Field | Shape | dtype | Description |
|-------|-------|-------|-------------|
| `X` | `(N, W, C)` | float32 | Window tensor |
| `y` | `(N,)` | int64 | Activity label index |
| `subject_id` | `(N,)` | int64 | Subject identifier |
| `node_id` | `(N,)` | int64 | Node identifier (0 for single-node) |
| `sensor_name` | `(N,)` | str | Sensor source name |
| `timestamp` | `(N,)` | int64 | Window start timestamp (ms) |
| `window_id` | `(N,)` | int64 | Monotonic window id |
| `split` | `(N,)` | str | `"train"`, `"val"`, or `"test"` |

## Tiny Fixtures

The `fixtures/` directory contains minimal real-format samples for smoke testing without downloading full datasets.

| Fixture | Format | Channels | Samples/window |
|---------|--------|----------|----------------|
| `uci_har_tiny/` | UCI HAR train/test + Inertial Signals | 9 (total_acc, body_acc, body_gyro × xyz) | 128 at 50Hz |
| `wisdm_tiny/` | WISDM CSV (user_id,activity,timestamp,x,y,z) | 3 (accel xyz) | 200 at 20Hz |
| `pamap2_tiny/` | PAMAP2 .dat (Protocol/subject*.dat) | 27 (hand/chest/ankle accel+gyro+mag × xyz) | 512 at 100Hz |

## Real Dataset Download Policy

Phase 1 intentionally does not pull large files automatically.

1. Download manually from the source URL (see `python -m swarm_sense.datasets.download --dataset <id> --out /tmp/dl --dry-run`).
2. Place in a local directory.
3. Pass `--input /path/to/downloaded/data` to `preprocess`.

This keeps CI/CD clean and avoids dataset license compliance issues.

### Real UCI HAR Usage

```bash
# After manual download from https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
python -m swarm_sense.datasets.preprocess --dataset uci_har \
    --input /path/to/UCI_HAR_Dataset --out /tmp/uci_real
```

The parser auto-detects nested directory layouts (e.g., `UCI HAR Dataset/train/...`).

### Real WISDM Usage

```bash
# After manual download from https://www.cis.ford.edu/wisdm/dataset.php
python -m swarm_sense.datasets.preprocess --dataset wisdm \
    --input /path/to/WISDM --out /tmp/wisdm_real
```

WISDM parser handles:
- CSV or TXT files in the input directory
- Trailing semicolons on lines (WISDM artifact)
- Malformed lines (skipped with warning)
- Case-insensitive activity names (Walking, walking, WALKING all valid)

### Real PAMAP2 Usage

```bash
# PAMAP2 data is at datasets/PAMAP2/pamap2+physical+activity+monitoring.zip
# Note: real .dat files may have permission issues (owned by UID 1009).
# Use the ZIP workaround or run with appropriate permissions.
python -m swarm_sense.datasets.preprocess --dataset pamap2 \
    --input /path/to/PAMAP2_Dataset --out /tmp/pamap2_real
```

PAMAP2 parser handles:
- Protocol/ and Optional/ subdirectories with subject*.dat files
- 54-column space-separated format: timestamp + activityID + heartRate + 51 IMU cols
- 12 activity classes (IDs 1-12), activity 0 (no activity) filtered
- Subject-disjoint split: subject_id % 10 >= 8 → test

## Registry

The following datasets are registered in `registry.py`:

- `synthetic` — generated in-process for smoke testing
- `uci_har` — 6 activities, 50Hz, 9 channels, subject_disjoint split
- `wisdm` — 6 activities, 20Hz, 3 channels, subject_disjoint split
- `pamap2` — 12 activities, 100Hz, 27 channels (3 sensors × 9 channels), subject_disjoint split
- `opportunity` — deferred (Phase 1/2)

## Testing

```bash
pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py tests/test_pamap2_parser.py -q
```
