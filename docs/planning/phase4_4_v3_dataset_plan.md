# Phase 4.4-v3 Dataset Plan

**Phase**: 4.4-v3 AutoRole Role Architecture and Dual Runtime
**Date**: 2026-05-02
**Status**: IN PROGRESS

## Overview

Phase 4.4-v3 uses a dual-scenario approach for dataset validation:
1. **HAR/PAMAP2**: Human activity recognition using wearable IMU sensors
2. **CWRU**: Case Western Reserve University bearing fault detection for industrial motor monitoring

This dual-scenario approach validates that the AutoRole architecture generalizes across:
- Consumer wearable sensors (HAR)
- Industrial condition monitoring (CWRU)

---

## Scenario 1: HAR/PAMAP2

### Dataset Characteristics
- **Name**: PAMAP2 (Physical Activity Monitoring)
- **Task**: 12-class human activity recognition
- **Sensors**: 3 IMU sensors (hand/wrist, chest, ankle) at 100Hz
- **Channels**: 27 channels (9 per sensor: accel + gyro + mag)
- **Classes**: lying, sitting, standing, walking, running, cycling, Nordic walking, ascending stairs, descending stairs, vacuum cleaning, ironing, rope jumping

### Dataset Access
- **Source**: PAMAP2 website (direct .dat files have permission issues)
- **Workaround**: ZIP archive extraction → inner PAMAP2_Dataset.zip
- **Extracted path**: `/tmp/swarm_sense_pamap2_extract/`
- **Format**: Space-separated .dat files per subject

### Preprocessing Requirements
1. **Filter activityId==0** (no activity / transient)
2. **Extract 9 channels per sensor** from 18-column IMU blocks (accel + gyro + mag)
3. **Z-score normalization** per channel (critical: scales vary 100x across channels)
4. **NaN handling**: ~0.31% NaN in real data, use np.nanmean/np.nanstd
5. **Windowing**: 5.12s window, 2.56s stride (100Hz → 512 samples per window)

### Windowing Contract
```
X: (N_windows, 512, 27) float32
y: (N_windows,) int64
subject_id: (N_windows,) int64
node_id: (N_windows,) int64 — 3-node splitting: hand[:9], chest[9:18], ankle[18:27]
sensor_name: (N_windows,) str — "imu"
timestamp: (N_windows,) int64 — ms
window_id: (N_windows,) int64
split: (N_windows,) str — "train" or "test"
```

### Node View Splitting (3-Node HAR)
- Node 0 (hand): channels 0-8 (hand accel + gyro + mag)
- Node 1 (chest): channels 9-17 (chest accel + gyro + mag)
- Node 2 (ankle): channels 18-26 (ankle accel + gyro + mag)

### Subject-Disjoint Split
- Subjects % 10 < 8 → train
- Subjects % 10 >= 8 → test

---

## Scenario 2: CWRU Industrial Fault Detection

### Dataset Characteristics
- **Name**: CWRU (Case Western Reserve University Bearing Fault Dataset)
- **Task**: 4-class motor bearing fault classification
- **Sensors**: Drive end + fan end accelerometers, 3-phase motor current
- **Sample Rate**: 12kHz or 48kHz native, downsampled to 1kHz for processing
- **Classes**: normal (0), inner_ring_fault (1), outer_ring_fault (2), ball_fault (3)
- **Load Conditions**: 0-3 HP motor loads

### Dataset Access
- **Source**: CWRU website (case.edu)
- **Format**: .mat files (MATLAB format, requires scipy.io.loadmat)
- **Status**: STUB — synthetic data generated for Phase 4.4-v3 development

### Preprocessing Requirements
1. **Load .mat files** using scipy.io.loadmat
2. **Extract 9 channels**: 3 DE accelerometer + 3 FE accelerometer + 3 motor current
3. **Downsample to 1kHz** if native rate is 12kHz or 48kHz
4. **Fault severity filtering**: 0.007", 0.014", 0.021" fault diameters
5. **Windowing**: 0.1s window (100 samples at 1kHz), 0.05s stride

### Windowing Contract
```
X: (N_windows, 100, 9) float32 — 9 channels
y: (N_windows,) int64 — 0-3
subject_id: (N_windows,) int64 — load condition identifier
node_id: (N_windows,) int64 — 0 (single-node baseline)
sensor_name: (N_windows,) str — "motor_current"
timestamp: (N_windows,) int64 — ms
window_id: (N_windows,) int64
split: (N_windows,) str — "train" or "test"
```

### Subject-Disjoint Split
- Load conditions 0-7 → train (8 load conditions)
- Load conditions 8-9 → test (2 load conditions)

---

## Dual-Scenario Validation Strategy

### Phase 4.4-v3 Goals
1. **Validate AutoRole architecture** on both HAR and industrial fault datasets
2. **Confirm role switching works** across different sensor modalities
3. **Verify memory constraints** are satisfied for ESP32-S3 deployment

### Expected Outcomes
| Metric | HAR/PAMAP2 | CWRU |
|--------|------------|------|
| Accuracy | >75% (12-class) | >90% (4-class) |
| Role switch latency | <50ms | <50ms |
| Memory footprint | <100KB SRAM | <100KB SRAM |
| Flash per role head | <50KB | <50KB |

---

## Parser Skeleton: CWRU

See `swarm_sense/datasets/parsers/cwru.py` for the CWRU parser skeleton.

### Key Functions
- `parse_cwru(root, window_sec, stride_sec)` — Main entry point, generates synthetic data
- `window_cwru_data(raw_data, window_sec, stride_sec)` — Windowing helper
- `read_cwru_mat(filepath)` — Stub for real .mat file parsing (requires scipy.io)

### Synthetic Data Generation
The CWRU parser stub generates synthetic data with:
- Class-specific frequency signatures (base_freq = 30 + class_idx * 5 Hz)
- Fault-specific amplitude modulation for fault classes
- Load-dependent scaling (subject_idx effect)
- 9-channel output (3 DE accel + 3 FE accel + 3 motor current)

---

## Preprocessing Pipeline

### PAMAP2 (Real Data)
```bash
# Extract PAMAP2 from ZIP
python -m swarm_sense.datasets.preflight --dataset pamap2 --input /path/to/PAMAP2_Dataset.zip

# Preprocess PAMAP2
python -m swarm_sense.datasets.preprocess \
    --dataset pamap2 \
    --input /tmp/swarm_sense_pamap2_extract/ \
    --out /tmp/pamap2_windowed.npz \
    --normalize zscore \
    --split-mode subject_disjoint
```

### CWRU (Synthetic for Phase 4.4-v3)
```bash
# Use synthetic CWRU data directly
python -c "from swarm_sense.datasets.parsers import parse_cwru; data = parse_cwru('/tmp/cwru_stub')"
```

---

## Next Steps

1. **Phase 4.4-v3**: Complete parser skeletons and integration tests
2. **Phase 4.5**: Execute real CWRU data acquisition and preprocessing
3. **Phase 4.6**: Full AutoRole validation on both HAR and CWRU datasets
