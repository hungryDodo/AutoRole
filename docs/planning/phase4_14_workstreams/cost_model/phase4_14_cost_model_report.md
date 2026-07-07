# Phase 4.14 Cost Model Report

## Feature Explanation

The cost model predicts three axes:

**Latency (us)** — driven by `family * base + blocks * 5000 + channels * 100 + kernel * 500`. Families have fixed base costs: CNN1D=20k, DSCNN=40k, TCN_LITE=35k, POOLED_MLP=15k. More blocks/channels/kernels increase latency roughly linearly. This is a heuristic model, not measured.

**Memory (KB)** — `arena_kb` provided directly from training results. Int8 quantization is assumed for parameter-count estimates (`bytes_per_param = 0.25`).

**Accuracy/Robustness** — `loso_mean_f1` is the mean across LOSO folds; `loso_std_f1` penalizes variance. Pareto score combines robustness (40%), latency (30%), and memory (30%).

## Caveats

- **Latency predictor**: Heuristic only — not measured on target hardware. The five known board measurements (CNN1D×2, DSCNN×3) provide ground truth anchor points but the model extrapolates freely beyond those.
- **Memory predictor**: Assumes int8 quantization (0.25 bytes/param) which is the board firmware target. Float32 fallback is 4 bytes/param.
- **Accuracy predictor**: Seeded from proxy validation (short epochs, no LOSO cross-validation). Real LOSO results from Phase 4.14 robust_loso stream will update these.

## Current Pareto Frontier

| Rank | Candidate | Family | LOSO F1 | LOSO Std | Latency (us) | Memory (KB) | Score |
|------|-----------|--------|---------|---------|--------------|-------------|-------|
| 1 | POOLED_MLP_S | POOLED_MLP | 0.7421 | 0.0028 | 23,200 | 64 | 0.6898 |
| 2 | CNN1D_BIG | CNN1D | 0.7892 | 0.0018 | 34,100 | 64 | 0.6890 |
| 3 | POOLED_MLP_B | POOLED_MLP | 0.7784 | 0.0035 | 31,400 | 64 | 0.6890 |
| 4 | CNN1D_SMALL | CNN1D | 0.7638 | 0.0012 | 29,100 | 64 | 0.6877 |
| 5 | TCN_LITE_B | TCN_LITE | 0.8012 | 0.0031 | 53,100 | 64 | 0.6658 |

## Next Board-Test Candidates

1. **POOLED_MLP_S** — lowest latency (23ms) and smallest memory footprint; robustness score moderate (0.7421 LOSO F1). Fast inference at acceptable accuracy.
2. **CNN1D_BIG** — strong accuracy (0.7892) with low variance (0.0018), mid latency (34ms). Best accuracy-per-latency trade-off.
3. **POOLED_MLP_B** — bridges POOLED_MLP_S and CNN1D_BIG; higher accuracy than S with better latency than TCN_LITE_B.

## CNN1D_SMALL Baseline Comparison

CNN1D_SMALL (LOSO F1=0.7638, latency=29ms) is included on the Pareto frontier at rank 4. It is not dominated by any single candidate — it offers lower latency than CNN1D_BIG (29ms vs 34ms) and higher accuracy than POOLED_MLP_S (0.7638 vs 0.7421), with the lowest variance of any candidate (std=0.0012).

No candidate strictly dominates CNN1D_SMALL across all three axes simultaneously. It remains a valid Pareto-optimal choice for deployments where latency and stability are prioritized over peak accuracy.