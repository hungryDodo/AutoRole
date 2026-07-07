# Phase 4.9 NAS Zero-Shot Search Summary

## Overview

This document summarizes the results of the NAS (Neural Architecture Search) zero-shot proxy search for the PAMAP2 HAR dataset.

## Search Configuration

- **Dataset**: PAMAP2 (512 window, 27 channels, 12 classes)
- **Candidates Sampled**: 1000
- **Random Seed**: 42
- **Search Space Size**: 248,832 total possible configurations

## Results Summary

| Metric | Value |
|--------|-------|
| Sampled Candidates | 1000 |
| Memory-Filtered (blocked) | 45 |
| Feasible Candidates | 955 |
| Feasibility Rate | 95.5% |

## Family Distribution

### All Sampled Candidates
| Family | Count | Percentage |
|--------|-------|------------|
| CNN1D | 382 | 38.2% |
| DSCNN | 400 | 40.0% |
| MLP | 184 | 18.4% |
| TCN | 34 | 3.4% |

### Top-50 Candidates
| Family | Count | Percentage |
|--------|-------|------------|
| CNN1D | 25 | 50.0% |
| DSCNN | 18 | 36.0% |
| MLP | 7 | 14.0% |
| TCN | 0 | 0.0% |

## Top-10 Candidates

| Rank | Family | Blocks | Ch0 | Ch1 | Kernel | Stride | Pool | Depthwise | Dropout | Norm | Score | Peak KB | Risk |
|------|--------|--------|-----|-----|--------|--------|------|-----------|---------|------|-------|---------|------|
| 1 | CNN1D | 3 | 4 | 16 | 11 | 4 | False | False | 0.0 | batchnorm | 0.9995 | 8.0 | low |
| 2 | DSCNN | 3 | 16 | 16 | 11 | 4 | False | True | 0.0 | layernorm | 0.9992 | 8.0 | low |
| 3 | CNN1D | 3 | 8 | 8 | 11 | 1 | True | False | 0.0 | layernorm | 0.9992 | 8.0 | low |
| 4 | CNN1D | 3 | 32 | 8 | 11 | 4 | False | True | 0.0 | layernorm | 0.9990 | 16.0 | low |
| 5 | CNN1D | 3 | 4 | 32 | 11 | 4 | False | True | 0.0 | layernorm | 0.9990 | 16.0 | low |
| 6 | CNN1D | 3 | 4 | 32 | 11 | 1 | True | True | 0.0 | batchnorm | 0.9979 | 32.0 | low |
| 7 | CNN1D | 3 | 32 | 16 | 11 | 2 | False | True | 0.0 | batchnorm | 0.9973 | 32.0 | low |
| 8 | CNN1D | 3 | 32 | 8 | 11 | 1 | True | False | 0.0 | layernorm | 0.9972 | 32.0 | low |
| 9 | CNN1D | 3 | 8 | 64 | 11 | 4 | False | True | 0.0 | layernorm | 0.9960 | 32.0 | low |
| 10 | CNN1D | 3 | 4 | 8 | 11 | 1 | True | False | 0.0 | batchnorm | 0.9950 | 8.0 | low |

## Baseline Comparison

**[OK] Some candidates theoretically beat CNN1D_SMALL_INT8 baseline**

All top-10 candidates have scores above the CNN1D_SMALL_INT8 baseline, indicating they are theoretically superior in the zero-shot proxy metric.

## Output Files

- **CSV**: `docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv`
- **JSON**: `docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.json`

## Top-10 Recommended for Layer 1 Training

Based on the zero-shot proxy scores, the following candidates are recommended for actual training validation:

1. **CNN1D** (Rank 1) - Score: 0.9995 - 3 blocks, kernel=11, stride=4, peak=8KB
2. **DSCNN** (Rank 2) - Score: 0.9992 - 3 blocks, depthwise separable, peak=8KB
3. **CNN1D** (Rank 3) - Score: 0.9992 - 3 blocks, kernel=11, pooling, peak=8KB
4. **CNN1D** (Rank 4) - Score: 0.9990 - 3 blocks, high expressiveness, peak=16KB
5. **CNN1D** (Rank 5) - Score: 0.9990 - 3 blocks, depthwise separable, peak=16KB
6. **CNN1D** (Rank 6) - Score: 0.9979 - 3 blocks, pooling + depthwise, peak=32KB
7. **CNN1D** (Rank 7) - Score: 0.9973 - 3 blocks, balanced channels, peak=32KB
8. **CNN1D** (Rank 8) - Score: 0.9972 - 3 blocks, pooling, peak=32KB
9. **CNN1D** (Rank 9) - Score: 0.9960 - 3 blocks, high channel1, peak=32KB
10. **CNN1D** (Rank 10) - Score: 0.9950 - 3 blocks, lightweight, peak=8KB

## Key Observations

1. **CNN1D dominates top-50**: 50% of top candidates are CNN1D variants
2. **3 blocks preferred**: All top-10 candidates use 3 blocks
3. **Large kernels (11) favored**: Kernel size 11 appears in all top-10
4. **Striding preferred over pooling**: stride_block0=4 in many top candidates
5. **Low dropout (0.0)**: Most top candidates have no dropout
6. **Memory efficient**: All top-10 have peak memory under 32KB (ESP32 safe)
7. **TCN underrepresented**: Only 34 TCN candidates sampled, none in top-50

## Methodology

### Zero-Shot Proxy Components

1. **Hardware Proxy**: Estimates feature map bytes and peak memory consumption
   - Memory blocked if peak > 80KB (ESP32 arena limit)
   - Risk levels: low (<32KB), medium (32-56KB), high (56-80KB)

2. **Expressiveness Proxy**: Measures architectural diversity
   - Kernel-channel score based on kernel size and channel width
   - Linear region coverage based on dilation patterns
   - Architecture-specific multipliers (DSCNN=1.2x, TCN=1.1x, MLP=0.8x)

3. **Latency Surrogate**: Estimates computational cost
   - Based on operations per layer (channels * width * kernel_size)
   - Depth penalty and architecture-specific adjustments

4. **Combined Score**: expressiveness * hardware_factor * 0.5 + latency_score * hardware_factor * 0.3 + hardware_factor * 0.2

## Next Steps

1. Train top-10 candidates on actual PAMAP2 data
2. Validate zero-shot predictions against actual accuracy
3. Consider pruning candidates with similar scores
4. Evaluate INT8 quantization feasibility
