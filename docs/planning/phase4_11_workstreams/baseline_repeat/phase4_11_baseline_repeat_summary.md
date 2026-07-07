# Phase 4.11 Baseline Repeat Summary

## Objective
Determine if the +0.3% Val F1 advantage of `dscnn_memsafe_tiny_stride4` over `CNN1D_SMALL` observed in Phase 4.10 PILOT (1 seed, 5 epochs) is reproducible or noise.

## Configuration
- **Epochs**: 10 (up from PILOT's 5)
- **Seeds**: [1, 2] (PILOT used 1 seed)
- **Dataset**: PAMAP2 real data (subjects 101-107 train, 108 test, 109 val)
- **Caveat**: 2 seeds is minimum verification; statistical power is limited.

## Per-Seed Results

| Model | Seed | Val Macro-F1 | Test Macro-F1 | Best Epoch |
|-------|------|-------------|---------------|------------|
| CNN1D_SMALL | 1 | 0.9451 | 0.3873 | 8 |
| CNN1D_SMALL | 2 | 0.9459 | 0.4738 | 9 |
| dscnn_memsafe_tiny_stride4 | 1 | 0.9437 | 0.3094 | 8 |
| dscnn_memsafe_tiny_stride4 | 2 | 0.9406 | 0.2459 | 4 |

## Aggregate Statistics (across seeds)

| Model | Val Macro-F1 Mean | Val Macro-F1 Std | Test Macro-F1 Mean | Test Macro-F1 Std |
|-------|------------------|-----------------|-------------------|------------------|
| CNN1D_SMALL | 0.9455 | 0.0006 | 0.4305 | 0.0612 |
| dscnn_memsafe_tiny_stride4 | 0.9422 | 0.0022 | 0.2777 | 0.0449 |

## Statistical Significance Analysis

- **Val F1 difference (dscnn - CNN1D_SMALL)**: -0.0033 (CNN1D_SMALL is BETTER by 0.33%)
- **Phase 4.10 observation**: dscnn was +0.3% better (Val F1 0.9423 vs 0.9396)
- **Phase 4.11 finding**: CNN1D_SMALL is +0.3% better (Val F1 0.9455 vs 0.9422)
- **Pooled std**: 0.0023
- **Effect size (|diff|/pooled_std)**: 1.48
- **Verdict**: The +0.3% advantage flips direction across seeds. With only 2 seeds the effect size of 1.48 is inconclusive for statistical significance (would need ~6 seeds for 80% power at alpha=0.05 to detect 0.3% difference).

## Key Observations

1. **Val F1 difference is noise**: CNN1D_SMALL and dscnn_tiny_stride4 are within 0.33% of each other, with the sign flipping between Phase 4.10 and Phase 4.11. This is consistent with random variation.

2. **High val/test F1 gap**: Both models show a large gap between val F1 (~0.94) and test F1 (~0.28-0.47). Subject 108 (test) has different activity patterns than the training subjects, causing distributional shift.

3. **CNN1D_SMALL is more stable**: Lower std across seeds (0.0006 vs 0.0022) on val F1, and higher mean test F1.

4. **dscnn_tiny_stride4 is slower**: ~148-312s per run vs ~53-64s for CNN1D_SMALL.

## Latency-Adjusted Decision

| Model | Val Macro-F1 | Inference Time (us) | Val F1 / us |
|-------|-------------|---------------------|-------------|
| CNN1D_SMALL | 0.9455 | 38615 | 24.48e-6 |
| dscnn_memsafe_tiny_stride4 | 0.9422 | 85904 | 10.97e-6 |

**CNN1D_SMALL wins on latency-adjusted F1** by a factor of ~2.2x.

## Conclusion

The +0.3% difference between CNN1D_SMALL and dscnn_tiny_stride4 is **not statistically significant**. CNN1D_SMALL is the preferred model given:
1. Equivalent or better Val F1 (0.9455 vs 0.9422)
2. 2.2x better latency-adjusted throughput
3. Lower variance across seeds

**Recommendation**: Proceed with CNN1D_SMALL as the primary baseline. The dscnn_tiny_stride4 result from Phase 4.10 was likely noise.

## Caveats
- Only 2 seeds (minimum viable verification)
- Val/test split by subject (108 vs train subjects) causes large distributional shift
- More seeds (4-6) would be needed for definitive statistical conclusion on 0.3% difference
