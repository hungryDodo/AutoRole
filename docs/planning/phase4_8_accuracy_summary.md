# Phase 4.8 PAMAP2 Direct Accuracy Measurement

**Date:** 2026-05-03T06:08:13.043011
**Dataset:** PAMAP2 (/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz)
**Config:** seeds=[1, 2, 3], epochs=5, normalize=zscore, split=window_random

## Architecture Notes

| Model ID | Architecture | Key Properties |
|----------|--------------|----------------|
| CNN1D_SMALL | CNN1DBaseline | Conv1d→ReLU→Pool(2)→Conv1d→ReLU→AvgPool→FC, hidden=32, ~16K params |
| CNN1D_TINY | CNN1DTiny | Conv1d(8,k=5)→ReLU→Conv1d(16,k=3)→ReLU→GAP→FC, ~2K params |
| dscnn_memsafe_tiny_stride4 | DSCNNMemSafeTinyStride4 | DWConv(stride=4)→BN→PWConv→BN→ReLU → DWConv→BN→PWConv→BN→ReLU→GAP→FC, stride4 at first DWConv (board-proven) |
| dscnn_memsafe_micro | DSCNNMemSafeMicro | DWConv(stride=2)→BN→PWConv(32)→BN→ReLU → DWConv→BN→PWConv(32)→BN→ReLU→GAP→FC, reduced channels (32 not 64) |

**Critical:** DSCNNBaseline (stride2 at pool) is NOT the same as dscnn_memsafe_tiny_stride4 (stride4 at DWConv). Do NOT conflate the two.

## Results

| model_id | seed | macro_f1 | accuracy | train_samples | test_samples | epochs | status |
|----------|------|----------|----------|---------------|-------------|--------|--------|
| CNN1D_SMALL | 1 | 0.9500 | 0.9412 | 1230 | 153 | 5 | ok |
| CNN1D_SMALL | 2 | 0.9342 | 0.9281 | 1230 | 153 | 5 | ok |
| CNN1D_SMALL | 3 | 0.9558 | 0.9477 | 1230 | 153 | 5 | ok |
| CNN1D_TINY | 1 | 0.7153 | 0.7908 | 1230 | 153 | 5 | ok |
| CNN1D_TINY | 2 | 0.7337 | 0.7712 | 1230 | 153 | 5 | ok |
| CNN1D_TINY | 3 | 0.7557 | 0.7974 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_tiny_stride4 | 1 | 0.9394 | 0.9281 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_tiny_stride4 | 2 | 0.9351 | 0.9216 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_tiny_stride4 | 3 | 0.9288 | 0.9216 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_micro | 1 | 0.7778 | 0.8562 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_micro | 2 | 0.7884 | 0.8693 | 1230 | 153 | 5 | ok |
| dscnn_memsafe_micro | 3 | 0.7890 | 0.8693 | 1230 | 153 | 5 | ok |

## Summary Statistics

**CNN1D_SMALL** (n=3 seeds)
- macro_f1: mean=0.9467 std=0.0091 min=0.9342 max=0.9558
- accuracy: mean=0.9390 std=0.0082 min=0.9281 max=0.9477

**CNN1D_TINY** (n=3 seeds)
- macro_f1: mean=0.7349 std=0.0165 min=0.7153 max=0.7557
- accuracy: mean=0.7865 std=0.0111 min=0.7712 max=0.7974

**dscnn_memsafe_tiny_stride4** (n=3 seeds)
- macro_f1: mean=0.9345 std=0.0044 min=0.9288 max=0.9394
- accuracy: mean=0.9237 std=0.0031 min=0.9216 max=0.9281

**dscnn_memsafe_micro** (n=3 seeds)
- macro_f1: mean=0.7851 std=0.0051 min=0.7778 max=0.7890
- accuracy: mean=0.8649 std=0.0062 min=0.8562 max=0.8693

## Statistical Comparison (macro_f1)

Ranking by mean macro_f1:
  1. CNN1D_SMALL: 0.9467 ± 0.0091
  2. dscnn_memsafe_tiny_stride4: 0.9345 ± 0.0044
  3. dscnn_memsafe_micro: 0.7851 ± 0.0051
  4. CNN1D_TINY: 0.7349 ± 0.0165

## Methodology

1. Data loaded from PAMAP2 windowed NPZ (subjects 101, 108)
2. Zscore normalization applied per channel (NaN→0 as imputation)
3. Split using window_random (random shuffle, same as Phase 4.7b)
4. Training set: 1230 samples
5. Validation set: 153 samples
6. Test set: 153 samples
7. Training: Adam lr=1e-3, batch=32, CE loss, 5 epochs
8. Evaluation: macro-F1 and accuracy on held-out test set

## Caveats

- **Architecture correctness**: CNN1D_TINY mirrors cnn1d_tiny from metadata. dscnn_memsafe_tiny_stride4 uses CORRECT stride4 at first DWConv (board-proven). dscnn_memsafe_micro mirrors dscnn_memsafe_micro_int8 with reduced channels.
- **Dataset limitations**: PAMAP2 has only 2 subjects (101, 108) in this split — generalizability to other subjects is not measured.
- **Epoch count**: 5 epochs is pilot-level; results reflect early-stage learning, not convergence.
- **No hyperparameter tuning**: Architecture choices are fixed; no search over lr, batch size, etc.
