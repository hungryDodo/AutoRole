# Phase 4.7 Accuracy Pilot Results

**Date:** 2026-05-02
**Branch:** nightly/phase4.7-autonomy
**Dataset:** PAMAP2 (windowed, from `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`)
**Split:** window_random
**Normalized:** zscore (global mean/std from train)

## Run Configuration

| Parameter | Value |
|-----------|-------|
| epochs | 5 |
| seed | 1 |
| limit_train | 1024 |
| limit_test | 512 (capped by split size — test split had 153) |
| normalize | zscore |
| representations | label_only |
| batch_size | 32 |
| optimizer | Adam (lr=1e-3) |
| val_fraction | 0.1 |

## Results

| Model | macro_f1 | accuracy | training_time_sec | num_params |
|-------|----------|----------|-------------------|------------|
| cnn1d | **0.7563** | 0.8497 | 2.21 | 17,164 |
| dscnn | **0.9167** | 0.9216 | 3.01 | 12,826 |

### Per-Model Details

**CNN1D (cnn1d)**
- val_f1 progression: 0.356 → 0.556 → 0.644 → 0.784 → 0.813
- test_macro_f1: 0.7563
- test_accuracy: 0.8497

**DS-CNN (dscnn)**
- val_f1 progression: 0.462 → 0.760 → 0.831 → 0.887 → 0.937
- test_macro_f1: 0.9167
- test_accuracy: 0.9216

## Interpretation

DS-CNN significantly outperforms CNN1D on PAMAP2:
- **+16.04 pp macro_f1** (0.9167 vs 0.7563)
- **smaller model** (12,826 params vs 17,164 params)
- **marginally slower** (3.01s vs 2.21s for 5 epochs on CPU)

The DS-CNN `dscnn_memsafe_tiny_stride4_int8` route is strongly supported by these numbers. It achieves higher accuracy with fewer parameters.

## Caveats

- Test split was limited to 153 samples (available test split size, not 512)
- Only seed=1, epochs=5 — this is a bounded pilot, not a full sweep
- Some NaN values existed in PAMAP2 data (0.3% of values, replaced with global mean during zscore normalization)

## Output Artifacts

All outputs in `/tmp/phase4_7_accuracy_pilot/`:
- `cnn1d_metrics.json` — full metrics for CNN1D
- `dscnn_metrics.json` — full metrics for DS-CNN
- `cnn1d_summary.csv` — CSV row for CNN1D
- `dscnn_summary.csv` — CSV row for DS-CNN
- `summary.csv` — combined summary