# Phase 4.15b Required Ablation Matrix

**Date**: 2026-05-03
**Phase**: 4.15b — Layer 1 Integration Synthesis

## Ablation Experiment Matrix

| Experiment | Priority | Current Status | Required Before Paper | Required Before Board |
|-----------|----------|----------------|----------------------|---------------------|
| N=5 gossip sweep | HIGH | Not done | YES | NO |
| N=10 scalability | MEDIUM | Not done | YES | NO |
| Position-aware data pipeline | HIGH | NOT DONE | YES | NO |
| Equal-gossip ablation | HIGH | N=3 done | N=5, N=10 | NO |
| CBBA baseline | HIGH | Not done | YES | NO |
| Real ESP-NOW test | HIGH | Not done | YES | YES (P0) |
| CNN1D_SMALL .tflite | HIGH | Not done | YES | YES (P0) |
| 19 regression fixes | HIGH | DONE (bug fixed) | YES | NO |
| Role switch timing | MEDIUM | Not done | YES | NO |
| PSRAM vs SRAM | MEDIUM | Not done | YES | YES (P1) |
| Topology sweep | MEDIUM | Not done | YES | NO |
| Distance sweep | MEDIUM | Not done | YES | NO |
| AutoRoleMoE multi-run LOSO | HIGH | Single run | YES | NO |
| Confidence-disabled CW-Gossip | HIGH | Implemented | YES | NO |
| Oracle baseline | HIGH | Implemented | YES | NO |

## Detailed Requirements

### HIGH PRIORITY

#### N=5 gossip sweep
- **Status**: Not done
- **Why needed**: Strengthens CW-Gossip packet loss claim from N=3 to N=5
- **Effort**: Medium (same infrastructure as N=3)
- **Risk**: Low

#### N=10 scalability
- **Status**: Not done
- **Why needed**: Shows logarithmic scaling of convergence rounds (theory predicts K_upper = 7 for N=3, 8 for N=5, 11 for N=10)
- **Effort**: Medium
- **Risk**: Low

#### Position-aware data pipeline
- **Status**: NOT DONE — PAMAP2 concatenates all positions into 27 channels
- **Why needed**: Role differentiation claim requires verifying that role heads actually specialize (hand/chest/ankle)
- **Approach**: Split PAMAP2 27 channels into 3 groups of 9 channels per position, feed each to separate role head
- **Effort**: High (requires data pipeline changes)
- **Risk**: Medium (may reveal role heads don't actually specialize)

#### Equal-gossip ablation (N=5, N=10)
- **Status**: N=3 done
- **Why needed**: Mandatory baseline for CW-Gossip claim
- **Effort**: Low (same infrastructure)
- **Risk**: Low

#### CBBA baseline
- **Status**: Not done
- **Why needed**: Proves custom auction beats standard CBBA for inference-head selection
- **Approach**: Implement simplified CBBA for comparison
- **Effort**: High
- **Risk**: Medium (CBBA may not be directly applicable to single-device setting)

#### Real ESP-NOW test
- **Status**: Not done
- **Why needed**: Validates simulated packet loss results on real hardware
- **Effort**: High (requires 2+ ESP32-S3 boards)
- **Risk**: Medium (real-world effects may differ from simulation)
- **Board-required**: YES (P0)

#### CNN1D_SMALL .tflite
- **Status**: Not done
- **Why needed**: Required for board smoke test before real-node experiment
- **Effort**: Medium (requires TFLM conversion)
- **Risk**: Low
- **Board-required**: YES (P0)

#### 19 regression fixes
- **Status**: DONE — `generate_candidates.py` KeyError: 'channels' bug fixed
- **Note**: CNN1D_SPACE["channels"] changed to CNN1D_SPACE["channels_block0"]
- **Verification**: generate_cnn1d_grid() now generates 1728 candidates

#### AutoRoleMoE multi-run LOSO
- **Status**: Single run (0.5535 ± 0.1062)
- **Why needed**: High variance (±0.1062) means single-run improvement is not statistically reliable
- **Effort**: Medium
- **Risk**: Low

#### Confidence-disabled CW-Gossip
- **Status**: Implemented in simulation
- **Why needed**: Proves confidence-weighting is essential (not just gossip)
- **Effort**: Low
- **Risk**: Low

#### Oracle baseline
- **Status**: Implemented in simulation
- **Why needed**: Provides upper bound for comparison
- **Effort**: Low
- **Risk**: Low

### MEDIUM PRIORITY

#### Role switch timing
- **Status**: Not done
- **Why needed**: Characterizes latency of role auction + role head switch
- **Effort**: Medium
- **Risk**: Low

#### PSRAM vs SRAM
- **Status**: Not done
- **Why needed**: Validates PSRAM hot/cold offload strategy
- **Effort**: Medium
- **Risk**: Low
- **Board-required**: YES (P1)

#### Topology sweep
- **Status**: Not done
- **Why needed**: Validates convergence theory across line/ring/full topologies
- **Effort**: Medium
- **Risk**: Low

#### Distance sweep
- **Status**: Not done
- **Why needed**: Characterizes ESP-NOW range effects on CW-Gossip
- **Effort**: Medium
- **Risk**: Low

## Experiment Execution Order

### Phase 4.16 (Board Prerequisites)
```
1. CNN1D_SMALL .tflite conversion (P0, blocking)
2. TFLM integration — autorole_model.h/autorole_memory.h (P0, blocking)
3. Board smoke test (P0, unblocks board experiments)
4. UART injection for real sensor data (P1)
5. ESP-NOW round-trip test (P1)
6. PSRAM arena characterization (P1)
```

### Phase 4.17 (Paper Prerequisites)
```
1. N=5 gossip sweep (HIGH)
2. N=10 scalability sweep (MEDIUM)
3. Position-aware data pipeline (HIGH — CRITICAL for role differentiation claim)
4. AutoRoleMoE multi-run LOSO (HIGH)
5. CBBA baseline (HIGH)
6. Equal-gossip N=5/N=10 (HIGH)
7. Confidence-disabled CW-Gossip (HIGH)
```

### Phase 4.18 (Paper Strength)
```
1. Real ESP-NOW CW-Gossip test (not simulated)
2. Role switch timing characterization
3. Topology sweep
4. Distance sweep
```

## Risk Assessment

| Experiment | Risk Level | Notes |
|-----------|-----------|-------|
| N=5/N=10 gossip | LOW | Same infrastructure, predictable results |
| Position-aware pipeline | MEDIUM | May reveal role heads don't specialize |
| CBBA baseline | MEDIUM | CBBA may not apply to single-device setting |
| Real ESP-NOW test | MEDIUM | Real-world packet loss may differ from simulation |
| AutoRoleMoE multi-run | LOW | Results predictable; may confirm or refute single-run |
| PSRAM vs SRAM | LOW | Well-characterized hardware behavior |

## Success Criteria

**Before Paper**:
- N=5/N=10 CW-Gossip confirms N=3 result (66.7% F1 at 20% loss)
- Position-aware pipeline confirms role head specialization
- AutoRoleMoE multi-run shows statistically significant improvement (p < 0.05)
- CBBA comparison shows custom auction advantage

**Before Board**:
- CNN1D_SMALL .tflite converts and runs on ESP32-S3
- TFLM integration compiles and invokes successfully
- Board smoke test passes (invoke latency measured)
