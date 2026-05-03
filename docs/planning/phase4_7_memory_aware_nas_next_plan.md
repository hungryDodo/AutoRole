# Phase 4.7 Memory-Aware NAS: Next Iteration Plan

**Date:** 2026-05-02
**Branch:** nightly/phase4.7-autonomy
**Status:** PLANNING

---

## 1. Calibration Status: Board Results Update Cost Model

### Board-Proven Calibration Points

| Model | Latency (ms) | Arena (KB) | Status |
|-------|-------------|------------|--------|
| CNN1D_SMALL_INT8 | 38.6 | 64 | **Baseline** |
| dscnn_memsafe_tiny_stride4_int8 | 85.9 | 64 | **Pareto viable** |
| dscnn_memsafe_micro_int8 | 98.9 | 64 | **Pareto viable** |

### Cost Model Updates Required

The three board-calibrated points anchor the surrogate cost model:

1. **Latency anchor for CNN1D small**: 38.6ms at 64KB arena - establishes the latency floor for lightweight CNN1D heads
2. **Latency anchor for DS-CNN tiny stride4**: 85.9ms - DS-CNN overhead is ~2.2x CNN1D at similar arena
3. **Latency anchor for DS-CNN micro**: 98.9ms - marginal latency increase (+13ms) for micro vs tiny variants

**Action:** Add `actual_min_arena` and `invoke_us` to the cost model to enable:
- Calibrated latency prediction (not just parameter-based estimation)
- Arena-aware scoring that distinguishes 38ms vs 99ms candidates

### Suggested Cost Model Fields

```python
@dataclass
class CalibratedCostPoint:
    model_id: str
    actual_min_arena_kb: float      # Board-measured minimum arena
    invoke_us: int                   # Board-measured inference time in microseconds
    accuracy: Optional[float] = None
    peak_memory_kb: float = 64.0     # From memory profiling
```

---

## 2. Next Candidate Batch Suggestions

### 2a. CNN1D Variants Around 38ms Baseline

**Goal:** Explore variants that maintain <50ms latency without exceeding 64KB arena.

Vary these dimensions without hurting latency:
- `head_channels`: Try 8 (smaller than baseline 16) to reduce compute
- `head_blocks`: Try 1 block instead of 2 if architecture permits
- `backbone_channels`: Keep at 32 (already minimal for shared backbone)
- `kernel_size`: Try smaller kernels (3 vs 5) for reduced compute

**Candidate configs to try:**
- `cnn1d_small_v2`: head_channels=8, head_blocks=1, kernel_size=3
- `cnn1d_ultra_light`: head_channels=8, head_blocks=1, kernel_size=3, stride=2

### 2b. DS-CNN Variants Targeting <80ms and 64KB Arena

**Goal:** Get DS-CNN latency below 80ms to compete with CNN1D baseline.

Key observations from calibration:
- dscnn_memsafe_tiny_stride4_int8 at 85.9ms suggests stride>1 helps
- dscnn_memsafe_micro_int8 at 98.9ms suggests micro variants add overhead

**Candidate configs to try:**
- `dscnn_tiny_stride4_v2`: head_channels=8, stride=4, keep depth minimal
- `dscnn_nano`: head_channels=8, stride=2, only 1 DSConv block
- `dscnn_light`: head_channels=16, stride=4, 1 block (sacrifices some accuracy for latency)

### 2c. Shared-Backbone + Small Role-Head Configs

The 64KB arena constraint is binding. Focus on configurations that maximize role head efficiency within the arena budget:

**Candidate configs to try:**
- `shared_bc32_light_head`: backbone_channels=32, head_type=cnn1d, head_channels=8
- `shared_bc32_dscnn_light`: backbone_channels=32, head_type=dscnn, head_channels=8
- `shared_bc16_tiny`: backbone_channels=16, head_type=cnn1d, head_channels=8 (reduces backbone DRAM)

---

## 3. Surrogate Cost Model Improvements

### Required Additions

**Add to `swarm_sense/search/memory_budget.py`:**

```python
@dataclass
class CalibratedCostModel:
    """Cost model with board-calibrated anchors."""

    # Board-calibrated points (populated from Phase 4.6 results)
    calibration_points: Dict[str, CalibratedCostPoint] = field(default_factory=dict)

    def predict_latency(self, config: Dict[str, Any]) -> float:
        """Predict latency using interpolated calibration."""
        # Use nearest calibration point for head_type + similar config
        head_type = config.get("head_type")
        head_channels = config.get("head_channels", 16)

        # Linear interpolation between calibration anchors
        if head_type == "cnn1d":
            # CNN1D small at 38.6ms is the baseline
            ratio = head_channels / 16.0  # normalize to baseline
            return 38.6 * ratio  # rough estimate
        elif head_type == "dscnn":
            # Use dscnn_tiny_stride4 at 85.9ms as baseline
            ratio = head_channels / 16.0
            return 85.9 * ratio
        return 100.0  # default fallback

    def predict_arena(self, config: Dict[str, Any]) -> float:
        """Predict minimum arena needed from calibration."""
        head_type = config.get("head_type")
        head_channels = config.get("head_channels", 16)

        # All board-proven configs use 64KB arena
        # Smaller configs might fit in 32KB
        if head_channels <= 8 and head_type == "cnn1d":
            return 32.0
        return 64.0
```

**Add to `swarm_sense/search/pareto_selector.py`:**

```python
# Add to Candidate.objectives
assert "actual_min_arena_kb" in cand.objectives
assert "invoke_us" in cand.objectives
```

---

## 4. Penalty Rules

Models exceeding these thresholds should be heavily penalized in surrogate scoring:

| Threshold | Condition | Penalty |
|-----------|-----------|---------|
| 128KB arena | `actual_min_arena_kb > 128` | Block from board testing (set accuracy = -inf) |
| 100ms latency | `invoke_us > 100000` | -0.2 accuracy penalty unless accuracy > 0.92 |
| 80ms latency | `invoke_us > 80000` | -0.1 accuracy penalty unless accuracy > 0.88 |

**Rationale:** The 64KB arena board results show we can achieve good latency within that budget. 128KB is a hard upper bound. 100ms is the outer boundary for real-time performance.

**Implementation in `staged_search.py`:**

```python
def _apply_penalty_rules(self, cand: Candidate) -> None:
    """Apply penalty rules to candidate objectives."""
    arena = cand.objectives.get("actual_min_arena_kb", 0)
    latency_ms = cand.objectives.get("invoke_us", 0) / 1000.0
    accuracy = cand.objectives.get("accuracy", 0.0)

    # Hard block: > 128KB arena
    if arena > 128.0:
        cand.state = ModelState.MEMORY_BLOCKED
        cand.objectives["accuracy"] = float('-inf')
        return

    # Soft penalties for high latency
    if latency_ms > 100.0 and accuracy < 0.92:
        cand.objectives["accuracy"] -= 0.2
    elif latency_ms > 80.0 and accuracy < 0.88:
        cand.objectives["accuracy"] -= 0.1
```

---

## 5. Selection Strategy

**Stage 5 pipeline (in order):**

1. **Static memory filter** (Stage 1-2): Reject any config where `predict_arena > 128KB`
   - This is a graph-only prefilter, no inference needed
   - Uses `memory_budget.py` `check_fit()` with conservative arena estimates

2. **Surrogate latency ranking** (Stage 2): Sort remaining by predicted latency
   - Keep top 100 candidates
   - Use `CalibratedCostModel.predict_latency()`

3. **Limited training** (Stage 3): Train only top 20 candidates
   - 1-2 epoch quick validation
   - Focus on F1 score, not absolute accuracy

4. **Board profile only Pareto** (Stage 4-5): Final selection from board results
   - Only board-proven candidates compete on Pareto frontier
   - Objectives: accuracy, latency_ms, actual_min_arena_kb
   - Memory bonus: +0.1 for arena < 64KB, +0.05 for arena < 128KB

---

## 6. Candidate YAML Config Stubs

```yaml
# Candidate 1: CNN1D Ultra-Light
cnn1d_ultra_light_int8:
  model_id: cnn1d_ultra_light_int8
  architecture: shared_backbone_plus_role_head
  backbone_channels: 32
  backbone_depth: 3
  head_type: cnn1d
  head_channels: 8
  head_blocks: 1
  kernel_size: 3
  stride: 2
  dtype: int8
  input_features: 64
  num_roles: 6
  embedding_dim: 32
  # Expected: ~30-35ms latency, 32-48KB arena
  # Target: beats CNN1D_SMALL baseline on latency
```

```yaml
# Candidate 2: DS-CNN Nano
dscnn_nano_stride2_int8:
  model_id: dscnn_nano_stride2_int8
  architecture: shared_backbone_plus_role_head
  backbone_channels: 32
  backbone_depth: 3
  head_type: dscnn
  head_channels: 8
  dsconv_blocks: 1
  stride: 2
  dtype: int8
  input_features: 64
  num_roles: 6
  embedding_dim: 32
  # Expected: ~65-75ms latency, 64KB arena
  # Target: DS-CNN with <80ms, competes with CNN1D baseline
```

```yaml
# Candidate 3: Shared Backbone Reduced
shared_bc16_cnn1d_light_int8:
  model_id: shared_bc16_cnn1d_light_int8
  architecture: shared_backbone_plus_role_head
  backbone_channels: 16
  backbone_depth: 2
  head_type: cnn1d
  head_channels: 8
  head_blocks: 1
  kernel_size: 3
  stride: 1
  dtype: int8
  input_features: 64
  num_roles: 6
  embedding_dim: 32
  # Expected: ~35-40ms latency, 32KB arena
  # Target: reduced backbone DRAM, still competitive latency
```

---

## 7. What NOT to Do

**Do NOT run heavy full training overnight.** The staged search strategy exists precisely to avoid expensive training of candidates that will be filtered out.

Specifically:

- **Do not** run full 50+ epoch training on candidates that haven't passed Stage 3 (surrogate latency filter)
- **Do not** board-profile more than 5 candidates per batch (stage4_top_k = 5 is intentional)
- **Do not** skip the memory filter stages - the 128KB arena block is a hard constraint
- **Do not** evaluate candidates with predicted arena > 128KB (they are pre-filtered, do not waste board time)
- **Do not** run Pareto selection without board calibration data - surrogate-only Pareto is unreliable for latency

---

## Summary: Next Steps

1. Update `CalibratedCostModel` in `memory_budget.py` with the three board-proven points
2. Add `actual_min_arena_kb` and `invoke_us` to candidate objectives
3. Implement penalty rules in `staged_search.py`
4. Generate the 3 YAML config stubs above
5. Run Stage 1-2 to confirm all 3 configs pass static prefilter
6. Run Stage 3 (limited training) on top 20 from Stage 2
7. Board profile top 5 from Stage 3
8. Compute Pareto frontier from board results