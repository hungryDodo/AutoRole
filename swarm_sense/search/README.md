# Memory-Aware NAS / Structured Search Framework

## Overview

The search framework generates architecture candidates for CNN1D, DS-CNN, and MLP models, scores them using a multi-objective cost model, and identifies Pareto-optimal candidates for board profiling.

## Search Space Definitions

### CNN1D Space
```python
CNN1D_SPACE = {
    "channels": [4, 8, 16, 32],
    "kernel_size": [3, 5, 7, 9],
    "blocks": [1, 2, 3],
    "pooling_stride": [1, 2, 4],
    "dtype": ["fp32", "int8"],
}
```

### DS-CNN Space
```python
DSCNN_SPACE = {
    "pointwise_channels": [4, 8, 16, 32],
    "depthwise_kernel": [3, 5, 7],
    "blocks": [1, 2, 3],
    "early_pooling": [True, False],
    "dtype": ["fp32", "int8"],
}
```

### MLP Space
```python
MLP_SPACE = {
    "pooled_input": [True, False],
    "hidden_size": [8, 16, 32, 64],
    "layers": [1, 2],
    "dtype": ["int8"],
}
```

Total combinations: 4x4x3x3x2 = 288 (CNN1D) + 4x3x3x2x2 = 576 (DS-CNN) + 2x4x2x1 = 16 (MLP) = 880 candidates

## Generating Candidates

```python
from swarm_sense.search import (
    generate_cnn1d_grid,
    generate_dscnn_grid,
    generate_mlp_grid,
    generate_all,
    filter_by_params,
    filter_by_dtype,
)

# Generate all candidates
all_candidates = generate_all()

# Filter by dtype
int8_only = filter_by_dtype(all_candidates, "int8")

# Filter by parameter budget
budget_candidates = filter_by_params(all_candidates, max_params=20000)
```

Each candidate has a unique `model_id` string:
- CNN1D: `cnn1d_ch16_k7_b2_p2_fp32`
- DS-CNN: `dscnn_pc16_dk5_b2_ep0_fp32`
- MLP: `mlp_p1_h32_l1_int8`

## Scoring Profiles

```python
from swarm_sense.search import score_profile, default_weights, pareto_front

# Score a model profile
weights = default_weights()
score = score_profile({"accuracy": 0.85, "latency_ms": 10.5, "arena_kb": 8.0}, weights)

# Find Pareto front
pareto = pareto_front(profiles, "accuracy", "latency_ms")
```

### Default Weights
```python
{
    "accuracy_weight": 1.0,
    "latency_penalty": 0.001,      # per ms
    "arena_penalty": 0.01,          # per KB
    "binary_penalty": 0.001,        # per KB
    "communication_penalty": 0.1,   # per byte
}
```

### Multi-Objective Score Formula
```
Score = accuracy_weight * accuracy
      - latency_penalty * latency_ms
      - arena_penalty * arena_kb
      - binary_penalty * binary_kb
      - communication_penalty * comm_bytes
```

## Relationship with Scheduler Characterization

The scheduler characterization (Phase 4.1/4.2) and NAS (this phase) form a **closed loop**:

1. **Characterization** measures arena, latency, binary size, and comm cost for different workload profiles on the ESP32
2. **Cost model** uses these measurements to weight penalties in the scoring function
3. **NAS** generates candidates and scores them using the calibrated cost model
4. **Selected candidates** are board-profiled to validate and refine the cost model
5. **Refined cost model** improves NAS scoring in the next iteration

This closed loop ensures the architecture search is grounded in real board measurements rather than theoretical estimates.

## Why Not Just Optimize for Accuracy?

Accuracy-only optimization fails for embedded deployment because:

1. **Arena (SRAM)**: ESP32 has only 320KB SRAM. Models exceeding this cannot run regardless of accuracy.
2. **Binary Size (Flash)**: Models exceeding flash budget cannot be flashed.
3. **Latency**: Real-time HAR requires inference within the sampling period (e.g., 50ms for 100Hz, 128-window).
4. **Communication Cost**: Over-the-air transmission of raw data vs. inference results has energy implications.

A Pareto-optimal search identifies candidates that achieve the best accuracy given hard constraints on latency, arena, and binary size.

## Phase 4.4 Plan: Train and Evaluate Candidates

1. Generate candidate list using `generate_all()`
2. Filter by parameter budget using `filter_by_params()`
3. For remaining candidates:
   - Build model from architecture spec
   - Train on server using available HAR datasets (Pamap2, UCI-HAR, WISDM)
   - Evaluate accuracy on validation split
4. Store results: `(model_id, accuracy, param_count, macs)`
5. Use `pareto_front_multi()` to identify candidates optimal across accuracy vs. complexity tradeoffs

## Phase 4.5 Plan: Board Profiling and Cost Model Calibration

1. Select top Pareto candidates from server-side evaluation
2. Flash each candidate to ESP32
3. Profile on-device:
   - **Latency**: Time for single inference (Timer-based)
   - **Arena**: Peak SRAM usage during inference (heap tracking)
   - **Binary size**: `idf.py size` output
   - **Comm cost**: Bytes transmitted per inference
4. Compare board measurements to estimates
5. Calibrate cost model weights:
   - Adjust penalties to minimize measurement-to-estimate error
   - Update `default_weights()` with calibrated values
6. Iterate: Re-score candidates with calibrated weights for next selection round