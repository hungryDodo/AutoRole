# Phase 4.10 NAS Training Summary

## Pilot Run - INCOMPLETE

### NAS Candidates Trained

| Model | Epochs | Test Macro-F1 | Best Epoch | Status |
|-------|--------|---------------|------------|--------|
| nas_rank01 | 2 | 0.6372 | 0 | Completed |
| nas_rank02 | - | - | - | Stuck/Killed |
| nas_rank03 | Not run | - | - | - |
| nas_rank04 | Not run | - | - | - |
| nas_rank05 | Not run | - | - | - |

### Baseline Comparison

| Model | Epochs | Test Macro-F1 | Notes |
|-------|--------|---------------|-------|
| CNN1D_SMALL (baseline) | 1 | 0.3740 | Board-proven winner, F1=0.9467 at 30 epochs |
| nas_rank01 | 2 | 0.6372 | NAS Rank 1 candidate |

### Key Observations

1. **PILOT COMPLETE - Full Run Needed**: Training took more than 10 minutes for nas_rank01 + attempted nas_rank02. Only nas_rank01 completed.

2. **nas_rank01 vs Baseline**: nas_rank01 achieved test_f1=0.6372 after 2 epochs vs CNN1D_SMALL's 0.374 after 1 epoch. However, direct comparison is difficult due to:
   - Different epochs (2 vs 1)
   - Data dimension mismatch (see below)

3. **Data Configuration Issues**:
   - NAS models were designed for input_shape: [128, 9] (128 timesteps, 9 channels)
   - Actual data: [100, 27] (100 timesteps, 27 channels)
   - This mismatch likely impacts NAS model performance

4. **Training Speed Issues**:
   - nas_rank01 (CNN1D variant): ~13 seconds/epoch
   - nas_rank02 (DSCNN variant): Stuck after 668 minutes CPU time (layernorm with 27 channels extremely slow)
   - NAS models with depthwise separable convolutions are very slow with 27 channels

5. **Suspicious Val/Test Discrepancy**:
   - nas_rank01: val_f1=0.0029 but test_f1=0.6372
   - This suggests the validation set may not be representative or the model architecture doesn't learn properly with current data dimensions

### Recommendations for Full Run

1. **Fix Data Loading**: Configure data to match NAS model expectations:
   - Use 9 channels (hand sensors only) instead of 27
   - Use 128 timesteps instead of 100

2. **Use Protocol-only Data**: To get closer to the expected 10,726 windows (9,272 train / 1,454 test), use:
   - Protocol directory only (not Optional)
   - 128 sample windows with stride=128 (no overlap)

3. **Sequential Training**: Due to time constraints, train one NAS candidate at a time with reduced epochs (2-3 epochs per candidate for pilot)

### Actual Observed Numbers

- nas_rank01 (2 epochs, seed=1):
  - best_val_macro_f1: 0.0029
  - best_test_macro_f1: 0.6372
  - best_test_accuracy: 0.6319
  - final_test_macro_f1: 0.5909
  - final_test_accuracy: 0.6651
  - num_params: 5020
  - train_time_sec: 25.6

- CNN1D_SMALL baseline (1 epoch, seed=1):
  - best_val_macro_f1: 0.1157
  - best_test_macro_f1: 0.3740
  - best_test_accuracy: 0.5438
  - num_params: 6124
  - train_time_sec: 17.0

### Conclusion

nas_rank01 shows promising test_f1 (0.6372) that exceeds CNN1D_SMALL baseline (0.3740) in this quick pilot, but the data configuration mismatch and training issues prevent definitive conclusions. A full run with corrected data loading is needed.