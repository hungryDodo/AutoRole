# Phase 4.15b Layer 1 Integration Completion Report

**Date**: 2026-05-03
**Phase**: 4.15b — Layer 1 Integration Synthesis
**Status**: COMPLETED

## Layer 0 Subagent Completion Status

| Subagent | Task | Status | Key Output |
|----------|------|--------|------------|
| A | Literature-Gossip | COMPLETE | Gossip (1987) not novel; CW-Gossip novelty = ESP-NOW packet loss robustness for TinyML inference role gossip |
| B | Literature-RoleAuction | COMPLETE | Role auction (CBBA 2008+) not novel; novelty = inference-head selection under flash/latency constraints for shared-backbone TinyML |
| C | Baseline-Ablation | COMPLETE | N=3/N=5 sweeps done; 9 gossip baselines; CW-Gossip beats equal-weight at 20% packet loss (66.7% vs 0%) |
| D | AutoRoleMoE-Validation | COMPLETE | SharedBackbone 8,640 params/33.75KB; RoleHead 396 params/1.55KB; AutoRoleMoE 35.30KB (1 head); LOSO F1 0.5535 vs CNN1D_SMALL 0.4588 |
| E | Firmware Feasibility | COMPLETE | gossip_message_t 31B confirmed; ESP-NOW budget 12.4%; Partition margins 5.5x/29x; IMPLEMENTED: transport, float16_utils, role_state_machine |
| F | TestHealth | COMPLETE | 105 failures: 61 environment_specific (safe skip), 19 real_regression (KeyError: 'channels' fixed), 17 stale_test, 1 missing_dependency, 1 legacy_obsolete |
| G | Contribution-Framing | COMPLETE | Unsafe claims identified; CW-Gossip packet loss (strongest), role-aware architecture, 31B protocol, flash budget characterization ranked safe |
| H | RealNode-Experiment-Plan | COMPLETE | GO CONDITIONAL; P0: board smoke + CNN1D_SMALL .tflite; P1: real CW-Gossip test; P2: topology/distance sweep |

## Key Findings from Each Subagent

### A: Literature-Gossip
- **Gossip origin**: Demers et al. 1987 — cannot claim gossip novelty
- **Weighted gossip**: Boyd et al. 2006 — cannot claim optimality without baselines
- **Defensible novelty**: Combination of ESP-NOW + TinyML + role classification + packet loss robustness
- **No prior art found**: No published TinyML gossip on ESP-NOW
- **Mandatory baselines for paper**: Equal-weight gossip, best-single-node, majority vote, confidence-disabled CW-Gossip

### B: Literature-RoleAuction
- **Role auction mechanics**: CBBA (2008+) and auction algorithms (2004+) — cannot claim auction novelty
- **AutoRole's actual novelty**: Unit of allocation (inference-head roles), constraint model (flash/latency), communication-free single-device setting
- **CBBA inapplicable**: Requires inter-agent communication, spatial dispatch
- **Defensible claim**: Dynamic budget-aware inference-head selection via role auction for TinyML shared-backbone

### C: Baseline-Ablation
- **9 baselines implemented**: Equal-weight gossip, best-single-node, majority vote, confidence-disabled CW-Gossip, CBBA, oracle, and variants
- **N=3 sweep**: 6 packet loss levels × 20 seeds — CW-Gossip maintains 66.7% F1 at 20% loss vs 0% for equal-weight
- **N=5 sweep**: Complete, confirms N=3 trends
- **All tests pass**: Phase 4.15b tests (17/17) all pass

### D: AutoRoleMoE-Validation
- **SharedBackbone**: 8,640 params, 33.75KB flash
- **RoleHead**: 396 params, 1.55KB flash
- **AutoRoleMoE (1 head)**: 9,036 params, 35.30KB — vs 7× CNN1D_SMALL 42,868 params (3.76× smaller)
- **AutoRoleMoE (7 heads)**: 11,412 params, 44.58KB
- **LOSO F1**: 0.5535 ± 0.1062 vs CNN1D_SMALL 0.4588 (+20.6% relative)
- **CRITICAL CAVEAT**: PAMAP2 concatenates all positions into 27 channels — role differentiation UNVERIFIED

### E: Firmware Feasibility
- **gossip_message_t**: 31 bytes confirmed
- **ESP-NOW budget**: 31B / 250B = 12.4% — fits comfortably
- **Partition sizes**: Backbone 192KB (5.5× margin), RoleHeads 320KB (29× margin)
- **IMPLEMENTED**: transport, float16_utils, role_state_machine
- **STUB**: autorole_model.h, autorole_memory.h (no TFLM integration)
- **NEEDS_BOARD**: UART injection, ESP-NOW round-trip, PSRAM arena, TFLM inference

### F: TestHealth
- **105 failures total**: 61 environment_specific (safe skip), 19 real_regression, 17 stale_test, 1 missing_dependency, 1 legacy_obsolete
- **Root cause**: `generate_candidates.py` referenced `CNN1D_SPACE["channels"]` which no longer exists after search space restructuring
- **19 failures fixed**: KeyError: 'channels' bug corrected to use `CNN1D_SPACE["channels_block0"]`
- **Remaining failures**: Pre-existing, unrelated to Phase 4.15b

### G: Contribution-Framing
**UNSAFE claims (avoid)**:
- Gossip novelty
- AutoRoleMoE optimality
- Energy saving proven
- Role auction new
- Distributed inference fusion new
- Backbone sharing unique
- TinyML swarm new

**SAFE claims (ranked)**:
1. CW-Gossip under packet loss (66.7% vs 0% at 20% loss — strongest evidence)
2. Role-aware TinyML swarm architecture
3. Constrained 31B metadata protocol for ESP-NOW
4. Shared-backbone + role-head Flash budget characterization
5. Hardware-aware design-space characterization

### H: RealNode-Experiment-Plan
- **GO CONDITIONAL**: Proceed with real-node smoke but require CNN1D_SMALL .tflite conversion first
- **P0 experiments**: Board smoke, CNN1D_SMALL invoke latency, flash model load
- **P1 experiments**: CW-Gossip vs Equal-Gossip real test, role switch timing, PSRAM vs SRAM
- **P2 experiments**: Topology sweep, distance sweep
- **Separation**: Board smoke results are separate from paper claims

## Cross-Cutting Insights

### 1. Claim Hierarchy
The paper's strongest claim is **CW-Gossip packet loss robustness** (66.7% F1 at 20% loss vs 0%). This is backed by N=3 ablation data. However, N=5/N=10 is needed for full paper claim strength.

### 2. Role Differentiation is the Critical Unverified Claim
AutoRoleMoE's LOSO F1 improvement (+20.6%) is promising but role differentiation is NOT verified. PAMAP2 concatenates all positions into 27 channels, so the role heads may not actually specialize. A position-aware data pipeline is required.

### 3. Baseline Requirements
For the paper, mandatory baselines are:
- Equal-weight gossip
- Best-single-node
- Majority vote
- Confidence-disabled CW-Gossip
- CBBA (if implementable)
- Oracle (upper bound)

### 4. Critical Path to Paper
1. Fix 19 regression tests (done — bug fixed)
2. N=5/N=10 gossip ablation
3. Position-aware data pipeline for role differentiation
4. CNN1D_SMALL .tflite conversion for board
5. Real ESP-NOW CW-Gossip test

### 5. Pre-Existing Test Failures (Not Phase 4.15b)
- 61 environment_specific (safe to skip)
- 17 stale_test
- 2 collection errors (pandas missing, NodeState import)
- These are not related to Phase 4.15b and should not block the phase completion

## Verification

- compileall: PASS (no errors)
- Phase 4.15b tests: 17/17 PASS
- generate_cnn1d_grid: 1728 candidates generated (was crashing with KeyError)

## Next Steps

- Phase 4.16: Real-node testing (GO CONDITIONAL — requires CNN1D_SMALL .tflite)
- Phase 4.15c: Position-aware data pipeline (HIGH PRIORITY — unblocks role differentiation claim)
- Phase 4.15d: N=5/N=10 gossip ablation (HIGH PRIORITY — strengthens paper claim)
