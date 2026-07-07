# Phase 4.16 GO/NO-GO Decision

**Date**: 2026-05-03
**Phase**: 4.16 — Real-Node Testing

## Recommendation: GO CONDITIONAL

**Decision**: GO CONDITIONAL
**Rationale**: Phase 4.15b validates the simulation and theory, but real-node testing has explicit prerequisites that must be met before hardware execution.

## GO CONDITIONS

The following prerequisites must be satisfied before Phase 4.16 real-node testing begins:

### P0 Prerequisites (Must Complete Before Any Board Test)

| Prerequisite | Status | Owner | Verification |
|---------------|--------|-------|--------------|
| CNN1D_SMALL .tflite conversion | NOT DONE | Firmware team | .tflite file exists and file size > 0 |
| TFLM autorole_model.h integration | NOT DONE | Firmware team | Compiles without errors |
| TFLM autorole_memory.h integration | NOT DONE | Firmware team | Compiles without errors |
| Board smoke test (empty invocation) | NOT DONE | Hardware team | invoke returns valid label |

### P1 Prerequisites (Must Complete Before Real Sensor Test)

| Prerequisite | Status | Owner | Verification |
|---------------|--------|-------|--------------|
| UART sensor injection | NOT DONE | Firmware team | Real sensor data reaches model |
| ESP-NOW round-trip test | NOT DONE | Hardware team | Bi-directional communication confirmed |
| PSRAM arena characterization | NOT DONE | Hardware team | Peak memory measured |

## NO-GO Triggers

Phase 4.16 real-node testing must NOT proceed if:

1. **CNN1D_SMALL .tflite does not exist or is corrupted**
   - Risk: Cannot validate board infrastructure
   - Mitigation: Generate .tflite before any board work

2. **TFLM integration fails to compile after 3 attempts**
   - Risk: Autorole firmware cannot run inference
   - Mitigation: Fall back to stub mode for infrastructure validation

3. **Board smoke test fails 3 consecutive times**
   - Risk: Board infrastructure is broken
   - Mitigation: Debug hardware connection before continuing

4. **invoke latency exceeds 10× expected (386ms for CNN1D_SMALL)**
   - Risk: Inference pipeline has major issue
   - Mitigation: Profile and identify bottleneck

## Experiment Sequence

### Stage 1: Infrastructure Validation (1-2 days)

```
Day 1:
  [ ] Generate CNN1D_SMALL .tflite
  [ ] Integrate TFLM autorole_model.h
  [ ] Integrate TFLM autorole_memory.h
  [ ] Compile firmware (stub mode)
  [ ] Flash to board
  [ ] Run board smoke test

Day 2:
  [ ] Verify invoke returns valid output
  [ ] Measure baseline latency (empty run)
  [ ] Characterize memory footprint
  [ ] Document baseline metrics
```

**Success criteria for Stage 1**:
- invoke returns valid label with confidence
- Latency < 500ms (10× expected 38.6ms)
- Memory footprint < 192KB backbone partition

### Stage 2: Real Sensor Integration (2-3 days)

```
Day 3-4:
  [ ] Implement UART sensor injection
  [ ] Connect real IMU sensor
  [ ] Verify sensor data format
  [ ] Run inference on real data
  [ ] Compare with server-side results

Day 5:
  [ ] ESP-NOW round-trip test
  [ ] Measure real packet loss
  [ ] Compare with simulation
```

**Success criteria for Stage 2**:
- Real sensor data produces valid inference
- Results match server-side ± 5%
- ESP-NOW round-trip < 50ms

### Stage 3: CW-Gossip Validation (3-5 days)

```
Day 6-10:
  [ ] Implement CW-Gossip on real hardware
  [ ] 2-node ESP-NOW test
  [ ] N=3 complete graph test
  [ ] Measure convergence rounds
  [ ] Compare with simulation (K_upper = 7)
  [ ] Inject packet loss and measure robustness
```

**Success criteria for Stage 3**:
- CW-Gossip converges in ≤ 10 rounds (K_upper = 7 expected)
- 20% packet loss condition: F1 > 50% (simulation showed 66.7%)
- Role switch timing < 100ms

## Success Criteria by Stage

### Stage 1: Infrastructure Validation
- [ ] CNN1D_SMALL .tflite generated and verified
- [ ] TFLM integration compiles
- [ ] Board smoke test passes
- [ ] invoke latency measured and documented
- [ ] Memory footprint characterized

### Stage 2: Real Sensor Integration
- [ ] UART injection works
- [ ] Real sensor data reaches inference
- [ ] Results match server-side
- [ ] ESP-NOW round-trip functional

### Stage 3: CW-Gossip Validation
- [ ] CW-Gossip protocol implemented
- [ ] Convergence rounds ≤ 10 (theory: 7 for N=3)
- [ ] Packet loss robustness demonstrated
- [ ] Role switch timing measured

## Separation: Board Results vs Paper Claims

**IMPORTANT**: Board results are **separate** from paper claims.

Board results demonstrate **feasibility**:
- Firmware runs on real hardware
- Inference latency measured
- Convergence happens in real conditions

Paper claims require **simulation + theory**:
- N=5/N=10 ablation confirms CW-Gossip superiority
- Statistical significance established
- Role differentiation verified

Board results **support** paper but do not **prove** claims. The paper's strongest claims come from simulation ablation, not board experiments.

## Resource Requirements

| Resource | Quantity | Notes |
|---------|----------|-------|
| ESP32-S3 boards | 3+ | For N=3 complete graph test |
| IMU sensor | 1 | For real sensor injection |
| USB-C cables | 3+ | Board connection |
| COM ports | 3+ | Serial connection |

## Timeline

```
Week 1: Stage 1 (Infrastructure)
Week 2: Stage 2 (Sensor Integration)
Week 3-4: Stage 3 (CW-Gossip Validation)
Week 5: Data analysis + Phase 4.17 prep
```

## Fallback Plan

If board experiments fail:

1. **TFLM integration fails**: Fall back to stub mode, validate infrastructure only
2. **Board doesn't flash**: Try different USB cable, different board
3. **ESP-NOW doesn't work**: Fall back to UART loopback for protocol testing
4. **Results don't match simulation**: Document discrepancy, investigate root cause

## Review Points

| Review | Timing | Decision |
|--------|--------|----------|
| Stage 1 gate | End of Day 2 | GO/NO-GO for Stage 2 |
| Stage 2 gate | End of Day 5 | GO/NO-GO for Stage 3 |
| Final review | End of Week 4 | Accept/results or iterate |

## Documents to Produce

- [ ] `phase4_16_board_setup.md` — Board connection and flashing instructions
- [ ] `phase4_16_infrastructure_results.md` — Stage 1 results
- [ ] `phase4_16_sensor_integration_results.md` — Stage 2 results
- [ ] `phase4_16_cwgossip_results.md` — Stage 3 results
- [ ] `phase4_16_final_report.md` — Complete Phase 4.16 summary
