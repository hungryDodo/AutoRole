# Phase 4.9: CWRU Parser Plan

## Dataset Overview

The Case Western Reserve University (CWRU) bearing fault dataset is the primary industrial fault dataset for Phase 4.9.

### Data Structure
- **Sampling rates**: 12kHz or 48kHz (two dataset versions)
- **Channels**: 9 total
  - Drive End (DE) accelerometer: x, y, z
  - Fan End (FE) accelerometer: x, y, z
  - Motor current: 3-phase (A, B, C)
- **Fault types**: Normal, Ball fault, Inner race fault, Outer race fault
- **Fault severities**: 0.007", 0.014", 0.021" (diameter in thousands of inches)
- **Load conditions**: 0 HP, 1 HP, 2 HP, 3 HP (motor speed varies)

### File Format
- MATLAB .mat files
- Files named by experiment type, e.g., `97.mat` for normal, `105.mat` for ball fault
- Real implementation requires `scipy.io.loadmat`

## Fault Classes

### Primary Classes (4-way)
| Class ID | Name | Description |
|----------|------|-------------|
| 0 | normal | Healthy bearing |
| 1 | ball_fault | Fault on ball bearing element |
| 2 | inner_race_fault | Fault on inner race |
| 3 | outer_race_fault | Fault on outer race |

### Extended Classes (12-way, with severity)
| Class ID | Name | Severity |
|----------|------|----------|
| 0 | normal | N/A |
| 1 | ball_fault_007 | Ball fault, 0.007" |
| 2 | ball_fault_014 | Ball fault, 0.014" |
| 3 | ball_fault_021 | Ball fault, 0.021" |
| 4 | inner_race_fault_007 | Inner race, 0.007" |
| 5 | inner_race_fault_014 | Inner race, 0.014" |
| 6 | inner_race_fault_021 | Inner race, 0.021" |
| 7 | outer_race_fault_007 | Outer race, 0.007" |
| 8 | outer_race_fault_014 | Outer race, 0.014" |
| 9 | outer_race_fault_021 | Outer race, 0.021" |
| 10 | outer_race_fault_center | Outer race (6 o'clock position) |
| 11 | outer_race_fault_opposite | Outer race (opposite to DE) |

## Channel Mapping

### Primary Channel: Drive End Accelerometer
- **DE x/y/z**: Primary channel for fault detection
- Sample rate: 12kHz or 48kHz
- For simulation: downsampled to 1kHz effective rate

### Secondary Channels
- **FE accelerometer**: Additional vibration data
- **Motor current**: Current measurement for motor health

## Windowing Strategy

### Parameters
| Parameter | Value | Notes |
|-----------|-------|-------|
| Window size | 128 or 256 samples | Depends on effective rate |
| Stride | 64 or 128 samples | 50% overlap |
| Effective sample rate | 1kHz | After downsampling |
| Window duration | ~128ms or ~256ms | |

### Downsample Strategy
```
Original: 12kHz or 48kHz
Downsample to: 1kHz (anti-aliasing filter first)
Window at 1kHz: 256 samples = 256ms
```

## Normalization

### Z-score per Channel
```python
for each channel in [DE_x, DE_y, DE_z, FE_x, FE_y, FE_z, curr_A, curr_B, curr_C]:
    mean = channel.mean()
    std = channel.std()
    channel_normalized = (channel - mean) / (std + 1e-8)
```

### Per-Experiment Normalization
- Normalize within each experiment file separately
- Do not mix different load conditions during normalization

## Implementation Tasks

### Phase 4.9 (Current)
1. **Pilot config**: `phase4_9_cwru_pilot.yaml`
   - Model: DSCNN or CNN1D (lightweight)
   - Dataset: CWRU synthetic (from existing stub)
   - Window: 256 samples
   - Classes: 4-way (normal + 3 faults)

### Phase 4.10+ (Future)
2. **Full parser**: `read_cwru_mat()` using scipy
   - Load real .mat files
   - Extract DE/FE accelerometer data
   - Handle motor current channels

3. **Data download script**
   - Download CWRU data from official source
   - Organize by fault type and severity

## Synthetic Data (Current Stub)

The existing stub (`parse_cwru()`) generates synthetic data with:
- 4 classes, 10 load conditions per class
- 100 windows per subject
- Class-specific frequency signatures
- Noise and load-dependent scaling

This is sufficient for pilot experiments without real CWRU data.

## Pilot Experiment Config

See `swarm_sense/experiments/configs/phase4_9_cwru_pilot.yaml` for:
- Model architecture (lightweight DSCNN)
- Training parameters
- Window size (256 samples)
- 4-class classification

## References

- CWRU Dataset: https://engineering.case.edu/areas/dynamics/cwru-bearing-dataset
- DOI: Not available publicly (requires registration)
- Alternative: Request access via CWRU website