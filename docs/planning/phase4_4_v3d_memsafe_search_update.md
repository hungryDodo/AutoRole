# Phase 4.4-v3d Memory-Safe Search Strategy Update

## Overview

This document describes the updates made to the NAS/search modules to incorporate memory-safe DS-CNN candidates for the Phase 4.4-v3d release.

## Changes Summary

### 1. Model State Tracking (`pareto_selector.py`)

Added `ModelState` enum to track candidate progression through the pipeline:

| State | Description |
|-------|-------------|
| `accuracy_unknown` | New model, not yet profiled (server training pending) |
| `board_pending` | Sent to Windows ESP32-S3 for testing |
| `memory_pass` | Peak memory < 128KB, eligible for board testing |
| `memory_blocked` | Peak memory > 128KB, not selectable for board |
| `board_priority_baseline` | High priority for immediate board testing (peak < 16KB) |

### 2. Candidate Class Enhancements

Added memory-aware properties and methods to `Candidate`:

- `peak_memory_kb`: Unified accessor for peak memory (supports both `peak_memory_kb` and `memory_kb` keys)
- `is_memory_safe`: Returns `True` if peak < 128KB
- `is_board_blocked`: Returns `True` if state is `MEMORY_BLOCKED`
- `memory_bonus()`: Returns memory bonus score (+0.1 for < 64KB, +0.05 for < 128KB)
- `state`: Added field to track `ModelState`

### 3. ParetoSelector Memory Methods

New methods in `ParetoSelector`:

| Method | Description |
|--------|-------------|
| `filter_memory_safe(candidates, threshold_kb=128)` | Filter by memory threshold |
| `exclude_blocked(candidates)` | Exclude `MEMORY_BLOCKED` models |
| `select_board_candidates(candidates, k=5)` | Prioritize candidates for board testing |
| `score_with_memory_bonus(cand)` | Score with memory bonus included |

### 4. Staged Search Updates (`staged_search.py`)

#### Stage 2 - Surrogate Cost Model
- Added `_classify_memory_state()` helper to classify candidates
- Sets candidate `state` based on memory thresholds:
  - < 16KB: `BOARD_PRIORITY_BASELINE`
  - < 128KB: `MEMORY_PASS`
  - >= 128KB: `MEMORY_BLOCKED`
- Tracks `memory_blocked` count in metrics

#### Stage 3 - Server Training
- Applies blocker penalty: memory_blocked models get `accuracy = -inf`
- Ensures blocked models cannot proceed to board testing

#### Stage 4 - Board Calibration
- Uses `select_board_candidates()` to prioritize testing
- Priority order: `BOARD_PRIORITY_BASELINE` -> `MEMORY_PASS` -> `BOARD_PENDING` -> safe `ACCURACY_UNKNOWN`

#### Stage 5 - Pareto Selection
- Excludes `MEMORY_BLOCKED` models from final selection
- Uses `score_with_memory_bonus()` for ranking
- Score formula: `base_score + memory_bonus`

### 5. Memory Scoring Formula

```
final_score = accuracy + (128KB - peak_bytes)/128KB * memory_bonus
```

Where:
- `memory_bonus = +0.1` for peak < 64KB
- `memory_bonus = +0.05` for peak < 128KB
- `memory_bonus = 0` for peak >= 128KB

This rewards smaller models without eliminating larger candidates entirely.

## Memory Classification for Known Models

| Model | Peak Memory | State |
|-------|-------------|-------|
| Original DS-CNN v2 (non-memsafe) | > 128KB | `MEMORY_BLOCKED` |
| CNN1D small/tiny INT8 | ~16KB | `BOARD_PRIORITY_BASELINE` |

## Search Strategy Priority

1. **Immediate Board Testing**: CNN1D INT8 models (board_priority_baseline)
2. **Next Round**: Memory-safe DS-CNN candidates (memory_pass)
3. **Blocked**: Original DS-CNN v2 - excluded from board selection

## Key Files Modified

- `swarm_sense/search/pareto_selector.py` - Added ModelState, memory tracking, board selection
- `swarm_sense/search/staged_search.py` - Memory classification, blocker penalty, memory-aware scoring
- `swarm_sense/search/__init__.py` - Export ModelState

## Verification

Run the search pipeline with memory-aware scoring:

```python
from swarm_sense.search import StagedSearch, MemoryBudget, ParetoSelector, ModelState

# Create staged search
search = StagedSearch(
    budget=MemoryBudget.esp32s3_default(),
    selector=ParetoSelector(),
)

# Run pipeline
configs = [...]  # Your model configs
final_candidates, results = search.run_staged_search(configs)

# Check memory states
for cand in final_candidates:
    print(f"{cand.model_id}: state={cand.state.value}, memory={cand.peak_memory_kb}KB")
```