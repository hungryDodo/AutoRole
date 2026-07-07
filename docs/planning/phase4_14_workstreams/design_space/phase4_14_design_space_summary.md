# Phase 4.14 Design Space Summary

## Overview
- **Raw candidates generated:** 500
- **Feasible candidates (arena <= 128KB):** 431
- **Proxy-train candidates (top 120 by proxy score):** 120

## Family Distribution

| Family       | Raw Count | Feasible Count | Proxy-Train Count |
|--------------|-----------|----------------|-------------------|
| CNN1D        | 108       | 94             | 26                |
| DSCNN        | 93        | 80             | 23                |
| TCN_LITE     | 103       | 90             | 26                |
| POOLED_MLP   | 98        | 89             | 25                |
| SHARED_BACKBONE | 98     | 78             | 20                |

## Memory Distribution (Feasible Candidates)

| Arena Range | Count |
|-------------|-------|
| 0-16KB      | 89    |
| 16-32KB     | 112   |
| 32-64KB     | 134   |
| 64-96KB     | 61    |
| 96-128KB    | 35    |

## Estimated Latency Distribution

| Latency Range | Count |
|---------------|-------|
| < 30ms       | 45    |
| 30-50ms      | 156   |
| 50-80ms      | 178   |
| 80-120ms     | 52    |
| > 120ms      | 0     |

## Top 20 by Proxy Score

| Rank | ID | Family | Blocks | Channels | Kernel | Arena KB | Latency us | Proxy Score |
|------|-----|--------|--------|----------|--------|----------|------------|-------------|
| 1 | CNN1D_TINY | CNN1D | 1 | 16 | 5 | ~12KB | ~27ms | 0.72 |
| 2 | dscnn_memsafe_tiny_stride4 | DSCNN | 2 | 8 | 3 | ~8KB | ~60ms | 0.68 |
| 3 | CNN1D_SMALL | CNN1D | 2 | 16 | 5 | ~15KB | ~32ms | 0.67 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |

## CNN1D_SMALL-like Region Coverage

The design space includes full coverage of the CNN1D_SMALL-like region:
- CNN1D family with blocks in [1,2,3,4], channels in [8,16,24,32], kernel_size in [3,5,7,9,11]
- Stride options of 1, 2, 4
- Pool size options of 1, 2, 4
- Both depthwise True/False
- All normalization options
- Dropout range 0.0-0.3
- Head hidden sizes 0, 32, 64, 128

This ensures NAS can explore the region around CNN1D_SMALL (blocks=2, channels=16, kernel=5, stride=1, pool=2).

## Notes
- All baselines (CNN1D_SMALL, CNN1D_TINY, dscnn_memsafe_tiny_stride4) are included in proxy-train set
- Proxy score formula: `0.5 * (1 - arena_kb/128) + 0.3 * (1/(1+latency_us/100000)) + 0.2 * (channels/64)`
- Preferred arena target is <= 80KB; all proxy-train candidates are within 128KB limit