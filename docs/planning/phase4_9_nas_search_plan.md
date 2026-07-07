# Phase 4.9 NAS/Search Plan

## Overview

Phase 4.9 implements real memory-aware NAS/search with staged candidate generation and filtering.

## Search Space Architecture

The search space is organized into four architecture families:

### CNN1D Family
- `channels`: [4, 8, 12, 16, 24, 32]
- `kernel_size`: [3, 5, 7, 9]
- `blocks`: [1, 2, 3]
- `stride`: [1, 2]
- `depthwise`: [True, False]
- `pool_size`: [None, 2, 4] (optional max pooling for temporal reduction)

### DS-CNN Memsafe Family
- `pw_channels`: [4, 8, 12, 16, 24, 32] (pointwise channels)
- `dw_kernel`: [3, 5, 7] (depthwise kernel)
- `blocks`: [1, 2]
- `stride_first`: [2, 4] (stride in first DWConv)

### TCN-lite (Temporal Convolutional Network)
- `channels`: [4, 8, 16]
- `kernel_size`: [3, 5]
- `dilations`: [[1, 2], [1, 2, 4]]

### Pooled MLP
- `hidden_size`: [16, 32, 64]
- `layers`: [1, 2]
- `pool_size`: [2, 4, 8]

## Staged Search Pipeline

### Stage 0: Candidate Generation
- Enumerate all architectures from search space
- Stratified sampling if candidates exceed max_candidates
- 966 total configurations available

### Stage 1: Static Filter
- Parameter count check against 128KB DRAM budget
- Structural validation (valid architecture type, positive dimensions)
- All int8 quantization for memory efficiency

### Stage 2: Surrogate Latency Model
- Uses board anchor points for interpolation:
  - CNN1D_SMALL_INT8: 38,615us (baseline)
  - CNN1D_TINY_INT8: 38,619us
  - dscnn_memsafe_stride4: 85,904us
  - dscnn_memsafe_micro: 98,919us
  - dscnn_stride2: 170,700us
  - DS-CNN_V2_TINY: 340,380us
- Filters candidates with latency > 200ms

### Stage 3: Training Selection
- Weighted scoring based on latency efficiency and model complexity
- Selects top-K candidates for training (default: 20)
- Balances low latency with reasonable model capacity

### Stage 4: Bounded Training
- Currently uses surrogate accuracy estimation
- Real training pipeline integration point
- Dataset: PAMAP2 (8 classes, 128 samples, 9 channels)

### Stage 5: Pareto Selection
- Multi-objective optimization across accuracy, latency, memory
- Pareto dominance-based frontier extraction

### Stage 6: Board Candidates
- Memory-safe selection (< 128KB)
- Prioritizes by accuracy
- Top candidates selected for ESP32-S3 deployment

## Board Anchor Points

Latency anchor points derived from Phase 4.4-v3 experiments:

| Model | Latency (us) | Memory | Macro F1 |
|-------|-------------|--------|----------|
| CNN1D_SMALL_INT8 | 38,615 | 64KB | 0.9467 |
| CNN1D_TINY_INT8 | 38,619 | 64KB | 0.7349 |
| dscnn_memsafe_stride4 | 85,904 | 64KB | 0.9345 |
| dscnn_memsafe_micro | 98,919 | 64KB | 0.7851 |
| dscnn_stride2 | 170,700 | - | - |
| DS-CNN_V2_TINY | 340,380 | 128KB | 0.9446 |

## Output Files

- `phase4_9_search_candidates.csv`: Pareto-optimal candidates
- `phase4_9_nas_search_plan.md`: This document
- `phase4_9_search_summary.md`: Search results summary
- `phase4_9_tflm_candidate_export_status.md`: Export pipeline status