# Phase 4.7b Accuracy Validation Summary

**Date:** 2026-05-03T05:18:53.389685
**Dataset:** PAMAP2 (/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz)
**Config:** seeds=[1, 2, 3], epochs=5, limit_train=1024, limit_test=512, normalize=zscore, split=window_random

## Architecture Notes

- **CNN1D_SMALL**: CNN1DBaseline (Conv1d→ReLU→Pool→Conv1d→ReLU→AvgPool→FC), hidden=32, kernel sizes 7/5
- **DSCNN (proxy for dscnn_memsafe_stride4_int8)**: DSCNNBaseline (DWConv→BN→PWConv→BN→ReLU→Pool → DWConv→BN→PWConv→BN→ReLU → AvgPool→FC)
  - NOTE: DSCNNBaseline uses stride2 at first pool, NOT stride4. This is an UPPER-BOUND proxy — the real board-proven `dscnn_memsafe_tiny_stride4_int8` with stride4 at first DWConv would likely have **lower** accuracy than measured here.
  - The architecture claim for `dscnn_memsafe_stride4` should NOT be inferred from this proxy.

## Results

| model | seed | macro_f1 | accuracy | train_samples | test_samples | epochs | status |
|-------|------|----------|----------|---------------|--------------|--------|--------|
| cnn1d | 1 | 0.9430 | 0.9412 | 1024 | 153 | 5 | ok |
| cnn1d | 2 | 0.9385 | 0.9346 | 1024 | 153 | 5 | ok |
| cnn1d | 3 | 0.9458 | 0.9346 | 1024 | 153 | 5 | ok |
| dscnn | 1 | 0.9557 | 0.9477 | 1024 | 153 | 5 | ok |
| dscnn | 2 | 0.9389 | 0.9281 | 1024 | 153 | 5 | ok |
| dscnn | 3 | 0.9393 | 0.9281 | 1024 | 153 | 5 | ok |

## Summary Statistics

**cnn1d** (n=3 seeds)
- macro_f1: mean=0.9424 std=0.0030
- accuracy: mean=0.9368 std=0.0031

**dscnn** (n=3 seeds)
- macro_f1: mean=0.9446 std=0.0078
- accuracy: mean=0.9346 std=0.0092

## Methodology

1. Data loaded from PAMAP2 windowed NPZ
2. Zscore normalization applied per channel
3. Split using window_random (random shuffle, no subject constraints)
4. Training set capped at 1024 samples (or full if smaller)
5. Test set capped at 512 samples
6. Training: Adam lr=1e-3, batch=32, CE loss
7. Evaluation: macro-F1 and accuracy on held-out test set

## Important Caveats

- DSCNN proxy does NOT directly measure `dscnn_memsafe_tiny_stride4_int8` which has stride4 at first DWConv. Architecture claim should NOT be made from this proxy.
- Results are bounded (limited train/test) and not representative of full-dataset accuracy.
- Epoch count is low (5) — results reflect early-stage learning, not convergence.
