# Phase 4.15 CWRU Industrial Fault Classification Summary

## Experiment Status

- **Date**: 2026-05-03
- **Dataset**: DATASET_MISSING — synthetic CWRU-like data used
- **Architecture**: CNN1D_SMALL (in_channels=1, window=400, channels=[16,32], dropout=0.1)
- **Epochs**: 50 | **Batch**: 64 | **LR**: 1e-3 | **Seed**: 42

## Results

| Sensor | Macro F1 | Accuracy | Params | Size (KB) | Train Time |
|--------|----------|----------|--------|-----------|------------|
| DE (Drive End) | 1.0000 | 1.0000 | 2,948 | 11.52 KB | 16.0s |
| FE (Fan End) | 1.0000 | 1.0000 | 2,948 | 11.52 KB | 18.9s |

### Per-Class F1 (final epoch, DE head)

| Class | F1 |
|-------|----|
| Normal | 1.0000 |
| Ball Fault | 1.0000 |
| Inner Race Fault | 1.0000 |
| Outer Race Fault | 1.0000 |

## Important Caveats

**Synthetic data — not real CWRU.** Dataset was unavailable in `/home/appuser/projects/datasets/`. Results reflect synthetic signal separability, not real-world bearing fault classification capability. Real CWRU data (12kHz/48kHz .mat files) would produce more realistic and varied results.

## Literature Comparison

| Study | Accuracy | Platform | Notes |
|-------|----------|----------|-------|
| **This experiment** (smoke test) | 100.0% (syn) | CPU/PyTorch | Synthetic data — not comparable |
| ESP32-S3 CWRU TinyML (Science China 2025) | 88.28% | ESP32-S3 | Real CWRU 4-class fault |

Real CWRU experiments on the ESP32-S3 platform achieved 88.28% accuracy, which represents a realistic benchmark for TinyML bearing fault classification. Our synthetic smoke test cannot be directly compared.

## Flash Budget

| Component | Size |
|-----------|------|
| CNN1D_SMALL single head (2,948 params float32) | **11.52 KB** |
| DE + FE dual-head combined | 23.04 KB |

## Notes

- The CWRUParser (`swarm_sense/datasets/parsers/cwru.py`) provides a real implementation path for .mat file loading via `scipy.io.loadmat`.
- The synthetic data uses subject-disjoint splits (subjects % 10 >= 8 → test), matching the load-level split strategy.
- Training converged quickly (epoch 10 onward at 100% test F1), suggesting the synthetic task is linearly separable.
- Real CWRU data with 12kHz/48kHz sampling would require target_fs=12000 or 48000, and window_size=1200 or 4800 respectively.