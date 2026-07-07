# Phase 4.11 NAS Shape Fix Summary

## Overview
Phase 4.11 addresses a critical bug where NAS search and training used hardcoded `[128, 9]` shape (128 timesteps, 9 channels) instead of the real PAMAP2 shape `[100, 27]` (100 timesteps, 27 features). This mismatch caused incorrect zero-shot proxy scores and sub-optimal candidate selection.

## Old vs New Shape

| Property | Old (Hardcoded) | New (Real PAMAP2) |
|----------|-----------------|-------------------|
| Timesteps | 128 | 100 |
| Channels | 9 | 27 |
| Total features | 1,152 | 2,700 |

## Hardcoded Locations Found and Fixed

### 1. `swarm_sense/search/generate_candidates.py`
- **Line 159**: `W, C = 128, 9` used in `estimate_params()`
- **Fix**: Changed to `W, C = input_timesteps, input_channels` with defaults `100, 27`
- Function signature updated: `estimate_params(candidate, input_timesteps=100, input_channels=27)`

### 2. `swarm_sense/search/memory_budget.py`
- **Line 103**: `arena = 128 * 9 * 4` in `_estimate_arena()`
- **Line 111**: `arena += 128 * head_channels * 4` intermediate activations
- **Line 115**: `arena += 128 * head_channels * 4 * 2` two stage activations
- **Fix**: All use `input_timesteps * input_channels * 4` with default 100, 27
- Function signature updated: `_estimate_arena(model_config, input_timesteps=100, input_channels=27)`

### 3. `swarm_sense/experiments/configs/phase4_10_candidates/*.yaml`
All 14 candidate configs updated from `input_shape: [128, 9]` to `input_shape: [100, 27]`:
- nas_candidate_01_cnn1d.yaml
- nas_candidate_02_dscnn.yaml
- nas_candidate_03_cnn1d.yaml
- nas_candidate_04_cnn1d.yaml
- nas_candidate_05_cnn1d.yaml
- nas_candidate_06_cnn1d.yaml
- nas_candidate_07_cnn1d.yaml
- nas_candidate_08_cnn1d.yaml
- nas_candidate_09_cnn1d.yaml
- nas_candidate_10_cnn1d.yaml
- baseline_cnn1d_small.yaml
- baseline_cnn1d_tiny.yaml
- baseline_dscnn_memsafe_tiny_stride4.yaml
- baseline_dscnn_memsafe_micro.yaml

## Search Results

### Search Parameters
- Dataset: pamap2
- Sampled candidates: 1,000
- Random seed: 42
- Total search space: 248,832 configurations

### Candidate Counts
| Metric | Count |
|--------|-------|
| Total sampled | 1,000 |
| Memory-blocked | 45 |
| Feasible (memory-pass) | 955 |

### Family Distribution
| Family | All Sampled | Top 50 |
|--------|-------------|--------|
| CNN1D | 382 | 25 |
| DSCNN | 400 | 18 |
| MLP | 184 | 7 |
| TCN | 34 | 0 |

## Top-10 Candidates

| Rank | Family | Blocks | ch0 | ch1 | Kernel | Stride | Pool | Depthwise | Score | Peak KB |
|------|--------|--------|-----|-----|--------|--------|------|----------|-------|---------|
| 1 | CNN1D | 3 | 4 | 16 | 11 | 4 | No | No | 0.9995 | 8.0 |
| 2 | DSCNN | 3 | 16 | 16 | 11 | 4 | No | Yes | 0.9992 | 8.0 |
| 3 | CNN1D | 3 | 8 | 8 | 11 | 1 | Yes | No | 0.9992 | 8.0 |
| 4 | CNN1D | 3 | 32 | 8 | 11 | 4 | No | Yes | 0.9990 | 16.0 |
| 5 | CNN1D | 3 | 4 | 32 | 11 | 4 | No | Yes | 0.9990 | 16.0 |
| 6 | CNN1D | 3 | 4 | 32 | 11 | 1 | Yes | Yes | 0.9979 | 32.0 |
| 7 | CNN1D | 3 | 32 | 16 | 11 | 2 | No | Yes | 0.9973 | 32.0 |
| 8 | CNN1D | 3 | 32 | 8 | 11 | 1 | Yes | No | 0.9972 | 32.0 |
| 9 | CNN1D | 3 | 8 | 64 | 11 | 4 | No | Yes | 0.9960 | 32.0 |
| 10 | CNN1D | 3 | 4 | 8 | 11 | 1 | Yes | No | 0.9950 | 8.0 |

## Legacy Configs Status

All Phase 4.10 candidate configs have been updated with `input_shape: [100, 27]`. No configs remain with the legacy `[128, 9]` shape in the phase4_10_candidates directory.

Note: Other configs in `swarm_sense/export/model/configs/` and `swarm_sense/export/espdl/configs/` still use `[128, 9]` for UCI HAR (which uses that shape). These are separate use cases and not PAMAP2-related.

## Next Training Candidates

The top-10 candidates from this search should be trained on real PAMAP2 data. Candidate selection should prioritize:
1. Memory-pass candidates (peak < 80KB arena limit)
2. Score > 0.99 for high expressiveness
3. Diversity across architecture families

Recommended candidates for Phase 4.11 training:
1. Rank 1: CNN1D (score=0.9995, peak=8KB) — lightweight champion
2. Rank 2: DSCNN (score=0.9992, peak=8KB) — depthwise separable
3. Rank 4: CNN1D-DW (score=0.9990, peak=16KB) — balanced
4. Rank 5: CNN1D-DW (score=0.9990, peak=16KB) — channel scaling
5. Rank 11: MLP (score=0.9931, peak=32KB) — diversity