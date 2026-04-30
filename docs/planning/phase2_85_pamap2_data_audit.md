# Phase 2.85: PAMAP2 Data Audit

**Date**: 2026-04-27
**Data Source**: `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`

## Basic Dataset Statistics

| Property | Value |
|----------|-------|
| X shape | (1536, 512, 27) |
| Window size | 512 timesteps |
| Number of channels | 27 |
| Total samples | 1536 |
| Train samples | 1024 |
| Test samples | 512 |
| Subjects | [101, 108] |

## Class Labels

**Unique labels in dataset**: [0, 1, 2, 3, 4, 5, 6, 11]

### Class Distribution by Split

| Class | Train Count | Test Count |
|-------|-------------|------------|
| 0 | 213 | 95 |
| 1 | 182 | 89 |
| 2 | 170 | 99 |
| 3 | 87 | 124 |
| 4 | 84 | 0 (NOT in test) |
| 5 | 92 | 60 |
| 6 | 79 | 0 (NOT in test) |
| 11 | 117 | 45 |

### Label Overlap Analysis

- **Labels in train but NOT in test**: [4, 6] — These classes are missing from the test set
- **Labels in test but NOT in train**: [] — All test labels appear in train

**Issue**: Classes 4 and 6 appear only in training data. This means the model cannot be evaluated on these classes and any test predictions for them will be incorrect.

## NaN Analysis

| Metric | Value |
|--------|-------|
| Total NaN count | 65,268 / 21,233,664 = 0.31% |

### NaN Distribution by Channel

| Channel(s) | NaN Count | Notes |
|------------|-----------|-------|
| ch0-ch8 | 3,406 each | First 9 channels heavily affected |
| ch9-ch17 | 1,513 each | Middle channels moderately affected |
| ch18-ch26 | 2,333 each | Last 9 channels moderately affected |

**All 27 channels contain NaN values.** Channels 0-8 have the highest NaN count (3,406 each).

## Channel Statistics

| Channel | Min | Max | Mean | Std | Notes |
|---------|-----|-----|------|-----|-------|
| ch0 | 30.25 | 34.69 | 32.70 | 1.18 | Temperature? Stable range |
| ch1 | -106.53 | 46.74 | -3.60 | 6.88 | Accelerometer X? |
| ch2 | -43.88 | 106.90 | 2.86 | 6.44 | Accelerometer Y? |
| ch3 | -55.96 | 116.98 | 3.59 | 3.53 | Accelerometer Z? |
| ch4 | -61.13 | 46.21 | -3.54 | 6.91 | Gyroscope X? |
| ch5 | -28.37 | 62.06 | 2.87 | 6.47 | Gyroscope Y? |
| ch6 | -47.05 | 60.84 | 3.78 | 3.54 | Gyroscope Z? |
| ch7 | -11.12 | 15.21 | -0.02 | 0.97 | Magnetometer X? |
| ch8 | -4.81 | 4.96 | 0.06 | 0.80 | Magnetometer Y? |
| ch9 | -13.63 | 12.89 | 0.68 | 1.77 | Inertial measurement |
| ch10 | -13.22 | 43.27 | 7.66 | 4.53 | Inertial measurement |
| ch11 | -25.89 | 14.93 | -0.28 | 5.09 | Inertial measurement |
| ch12 | -11.30 | 12.67 | 0.53 | 1.76 | Inertial measurement |
| ch13 | -17.46 | 39.00 | 7.67 | 4.55 | Inertial measurement |
| ch14 | -23.14 | 13.39 | 0.04 | 5.09 | Inertial measurement |
| ch15 | -2.72 | 6.36 | 0.00 | 0.34 | Small magnitude |
| ch16 | -4.67 | 3.85 | 0.06 | 0.49 | Small magnitude |
| ch17 | -2.34 | 1.85 | -0.03 | 0.29 | Small magnitude |
| ch18 | -155.36 | 152.20 | -0.06 | 7.23 | High dynamic range |
| ch19 | -64.89 | 83.88 | -3.58 | 3.70 | |
| ch20 | -46.95 | 61.97 | 7.85 | 6.43 | |
| ch21 | -61.90 | 62.01 | 0.05 | 6.81 | |
| ch22 | -48.65 | 44.23 | -3.18 | 3.52 | |
| ch23 | -11.07 | 12.68 | 0.06 | 0.89 | |
| ch24 | -4.57 | 4.28 | 0.01 | 0.62 | Small magnitude |
| ch25 | -11.62 | 9.38 | 0.00 | 1.77 | |
| ch26 | -172.87 | 71.49 | -43.95 | 27.29 | **Largest mean magnitude** |

### Key Observations

1. **Channel 0** has very different scaling (30-35 range) compared to other channels — likely temperature in Celsius
2. **Channel 26** has the largest mean magnitude (-43.95) and high std (27.29) — may need special attention during normalization
3. **Channels 15-17, 24** have small std values (< 1.0) suggesting normalized or low-variance signals
4. **Channels 1-6** appear to be accelerometer/gyroscope data with similar ranges

## Recommendations

1. **Handle NaN values**: The 0.31% NaN rate is manageable. Use `nanmean`/`nanstd` for normalization to ignore NaNs.

2. **Missing classes in test**: Consider whether classes 4 and 6 should be added to test set or if evaluation should be restricted to common classes.

3. **Channel normalization**: Apply z-score normalization per-channel using train-only statistics. This is critical because:
   - Channel 0 is on a completely different scale (30+ vs near 0)
   - Channel 26 has much larger magnitude than other channels
   - Some channels have very small ranges (std < 1)

4. **Apply normalization before training**: Normalize both train and test data using train-only computed mean/std.
