# Phase 4.4-v3 Memory-Aware NAS Plan

## Overview

Phase 4.4-v3 implements **staged memory-aware neural architecture search** for AutoRole perception role heads. The approach progressively narrows the search space through increasingly expensive evaluation stages, using Pareto optimization for multi-objective selection.

## Memory-Aware Search Closed Loop

The search pipeline follows the closed-loop architecture:

```
search → characterize → calibrate → search
```

This iterative approach ensures that only models that actually fit in memory are considered, and real hardware measurements guide the search.

## Staged Search Pipeline

### Stage 1: Static Graph Prefilter

**Purpose**: Fast rejection of structurally invalid candidates.

- No inference required
- Checks structural constraints:
  - Valid head_type (cnn1d, dscnn, identity)
  - Positive head_channels
  - Valid backbone_depth

**Cost**: O(N) where N = number of candidates

### Stage 2: Surrogate Cost Model

**Purpose**: Estimate memory footprint without running models.

- Estimates parameter count from architecture
- Estimates flash size (includes dtype overhead)
- Filters candidates exceeding memory budget:
  - ESP32-S3 DRAM: 284 KB
  - Flash model: 1 MB max

**Cost**: O(N) analytical calculation

### Stage 3: Server-Side Training

**Purpose**: Accuracy/F1 estimation on server hardware.

- Trains top-K candidates from Stage 2
- Evaluates on validation dataset
- Augments candidates with accuracy metrics

**Cost**: O(K * T) where K = top-K candidates, T = training time

### Stage 4: Board Calibration

**Purpose**: Real hardware validation on ESP32-S3.

- Runs calibrated models on actual hardware
- Measures:
  - Real latency (ms)
  - Memory usage (KB)
  - Throughput (samples/sec)

**Cost**: O(K * B) where K = top-K candidates, B = board time

### Stage 5: Pareto Selection

**Purpose**: Multi-objective optimization across all metrics.

- Objectives:
  - Accuracy (maximize)
  - Memory (minimize)
  - Latency (minimize)
  - Flash size (minimize)
- Selects non-dominated candidates

**Cost**: O(N^2) Pareto frontier computation

## Search Space Definition

### Role Head Search Dimensions

The role head search space is defined in `role_head_search.py`:

| Dimension | Options | Description |
|-----------|---------|-------------|
| backbone_channels | [8, 16, 32, 64] | Shared backbone channel count |
| backbone_depth | [2, 3, 4] | Shared backbone block count |
| head_type | [cnn1d, dscnn, identity] | Head architecture type |
| head_channels | [8, 16, 32] | Head channel count |

**Note**: Backbone is FIXED in this phase (not searched) to reduce search space.

### Search Space Size

- Total head combinations: 3 (head_type) × 3 (head_channels) = **9 candidates**
- This is intentionally small to enable exhaustive search

## Budget Constraints

### ESP32-S3 Memory Map

| Region | Size | Purpose |
|--------|------|---------|
| Internal DRAM | 284 KB | Model parameters, activations |
| Flash (model) | 1 MB | Compiled model binary |
| PSRAM | 0 KB | Not available in current config |
| Arena | 64 KB | Working memory for inference |

### Budget Checking

The `MemoryBudget` class in `memory_budget.py` implements budget checking:

```python
budget = MemoryBudget.esp32s3_default()
result = budget.check_fit(config, params, flash)
if result["fits"]:
    # Model fits in memory
```

## Expected Outcomes

### Phase 4.4-v3 Deliverables

1. **RoleHeadSearchSpace**: Search space enumeration for role heads
2. **MemoryBudget**: Budget-aware model fitting validation
3. **ParetoSelector**: Multi-objective Pareto optimization
4. **StagedSearch**: Full 5-stage search pipeline

### Validation Criteria

- All 9 role head configurations generate valid candidates
- Memory budget checking correctly identifies fitting models
- Pareto frontier computation correctly identifies non-dominated candidates
- All 5 stages execute without errors
- Existing Phase 4.3 search tests still pass

### Integration Points

- Stage 3 training hooks into existing `swarm_sense/models/` model builders
- Stage 4 calibration hooks into ESP32-S3 deployment pipeline
- Pareto selection integrates with `score_model_profile.py` objectives

## File Structure

```
swarm_sense/search/
├── role_head_search.py    # Role head search space
├── memory_budget.py        # Memory budget constraints
├── pareto_selector.py     # Multi-objective Pareto selection
├── staged_search.py       # 5-stage search pipeline
├── search_space.py        # Phase 4.3: CNN1D, DS-CNN, MLP spaces
├── generate_candidates.py # Phase 4.3: Candidate enumeration
└── score_model_profile.py # Phase 4.3: Model profiling
```

## Next Steps

### Phase 4.4-v4 (Future)

- Bayesian optimization for surrogate modeling
- Genetic algorithms for population-based search
- Gradient-based architecture search

### Integration with Phase 4.3

- Role heads evaluated with fixed backbone from Phase 4.3
- Pareto selection considers both backbone and head choices
- End-to-end AutoRole optimization
