# Phase 4.3: Memory-Aware NAS / Structured Search Plan

## Objective

Build a structured search framework that generates CNN1D, DS-CNN, and MLP architecture candidates and scores them using a multi-objective cost model (accuracy + latency + arena + binary size + communication cost).

## 1. Why Scheduler Characterization and NAS Form a Closed Loop

The scheduler characterization (Phase 4.1/4.2) and NAS search (Phase 4.3) are interdependent:

1. **Characterization measures real costs**: The scheduler characterization phase measures actual arena usage, inference latency, binary size, and communication costs for different model configurations on the physical ESP32 hardware.

2. **Cost model needs ground truth**: The NAS scoring function relies on cost penalties for arena, latency, binary size, etc. Without real measurements, these penalties are guesses that lead to poor architecture choices.

3. **NAS generates candidates**: The search framework enumerates architecture candidates and uses the cost model to score them before board profiling.

4. **Board profiling validates**: Selected candidates are flashed and profiled on-target, producing real measurements that either validate or contradict the cost model.

5. **Calibration closes the loop**: Differences between estimated and measured costs are used to recalibrate the cost model weights. This refined cost model improves the next NAS iteration.

Without this closed loop, we risk:
- Selecting architectures that exceed SRAM budget
- Prioritizing models with poor real-time performance
- Missing Pareto-optimal candidates due to incorrect penalty weights

## 2. Why We Cannot Optimize for Accuracy Alone

Embedding-aware neural architecture search requires multi-objective optimization because:

| Constraint | ESP32 Limit | Why It Matters |
|------------|-------------|----------------|
| Arena (SRAM) | 320 KB | Model must fit in memory during inference. Exceeding causes crash. |
| Binary Size (Flash) | 4 MB (partitions vary) | Model must be flashable. Large models may not fit in OTA partition. |
| Latency | < sampling period | Real-time HAR requires inference within window stride (e.g., 50ms at 100Hz). |
| Comm Cost | Energy budget | Transmitting raw data vs. inference results has direct energy impact. |

A model with 95% accuracy that requires 400KB arena is **useless** for ESP32 deployment. Similarly, a 90% accurate model with 200ms latency fails real-time requirements.

The multi-objective score captures these constraints:
```
Score = accuracy_weight * accuracy
      - latency_penalty * latency_ms
      - arena_penalty * arena_kb
      - binary_penalty * binary_kb
      - communication_penalty * comm_bytes
```

## 3. Phase 4.4: Train and Evaluate Candidates

### Step 1: Candidate Generation
```python
from swarm_sense.search import generate_all, filter_by_params, filter_by_dtype

candidates = generate_all()  # 880 total candidates
candidates = filter_by_params(candidates, max_params=20000)  # SRAM budget
candidates = filter_by_dtype(candidates, "int8")  # Quantized for efficiency
```

### Step 2: Server-Side Training
- Build model architecture from candidate spec for each candidate
- Train on HAR datasets: Pamap2, UCI-HAR, WISDM
- Evaluate on validation split
- Store: `(model_id, accuracy, param_count, macs)`

### Step 3: Server-Side Evaluation
- Run inference on validation set
- Collect metrics: accuracy, flops, param count
- These serve as pre-board profiling estimates

### Step 4: Pareto Filtering
```python
from swarm_sense.search import pareto_front_multi

pareto_candidates = pareto_front_multi(profiles, ["accuracy", "latency_ms", "arena_kb"])
```

### Expected Output
- CSV/JSON with columns: `model_id, architecture, accuracy, params, macs, latency_ms (estimated), arena_kb (estimated)`
- Ranked list of Pareto-optimal candidates

## 4. Phase 4.5: Board Profiling and Cost Model Calibration

### Step 1: Select Candidates for Profiling
- Choose top N candidates from Pareto front (e.g., N=10-20)
- Prioritize diversity across architecture families

### Step 2: Flash and Profile on ESP32
For each selected candidate:

| Metric | Measurement Method |
|--------|-------------------|
| Latency | Timer-based: start before inference, end after, repeat N times, average |
| Arena | heap_caps_get_largest_free_block() during inference |
| Binary Size | `idf.py size` or esptool output |
| Comm Cost | Bytes transmitted per inference cycle |

### Step 3: Compare Estimates vs. Measurements
```
error_latency = |measured_latency - estimated_latency| / measured_latency
error_arena = |measured_arena - estimated_arena| / measured_arena
```

### Step 4: Calibrate Cost Model Weights
Adjust penalty weights to minimize overall error:
```python
def calibrate_weights(profiles, measured, estimated):
    # Use least-squares or similar to fit weights
    # that make estimated_score correlate with measured_performance
```

### Step 5: Iterate
1. Re-score all candidates with calibrated weights
2. Re-run Pareto filtering
3. Select new candidates for profiling
4. Refine weights further

## 5. Selecting the Pareto Front

### Problem Definition
Given multiple objectives (accuracy, latency, arena, binary size, comm cost), find the set of non-dominated candidates.

A candidate **A** dominates candidate **B** if:
- A is better or equal in all objectives (higher accuracy, lower latency, lower arena, etc.)
- A is strictly better than B in at least one objective

### Multi-Objective Pareto Front
```python
from swarm_sense.search import pareto_front_multi

# All objectives treated as "higher is better"
# (for cost metrics, negate values before passing)
pareto = pareto_front_multi(profiles, ["accuracy", "-latency_ms", "-arena_kb", "-binary_kb"])
```

### Tradeoff Visualization
Plot Pareto front on 2D slices (e.g., accuracy vs. latency) to visualize tradeoff curves and select candidates for different deployment scenarios:
- **Low-power mode**: Prioritize latency, arena, comm cost over accuracy
- **High-accuracy mode**: Accept higher latency/arena for better accuracy

### Candidate Selection Strategy
1. Identify Pareto front
2. For each Pareto candidate, compute composite score with calibrated weights
3. Select top-K candidates spanning the Pareto front
4. Board-profile selected candidates for validation

## Deliverables

- [x] `swarm_sense/search/__init__.py` - Package init
- [x] `swarm_sense/search/search_space.py` - Search space definitions and candidate classes
- [x] `swarm_sense/search/generate_candidates.py` - Candidate enumeration and filtering
- [x] `swarm_sense/search/score_model_profile.py` - Multi-objective scoring and Pareto front
- [x] `swarm_sense/search/README.md` - Framework documentation
- [ ] Phase 4.4: Training infrastructure (next phase)
- [ ] Phase 4.5: Board profiling and calibration (subsequent phase)

## Dependencies

- Pure Python (no heavy ML framework dependencies)
- Server-side only (no real board tests required for this phase)
- Works with existing datasets in `swarm_sense/datasets/`