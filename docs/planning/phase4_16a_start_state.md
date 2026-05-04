# Phase 4.16a Start State

**Branch:** `phase4.16a-preboard-hardening`
**Created from:** `phase4.15b-novelty-baseline-audit` (HEAD: `80151ff`)
**Date:** 2026-05-04

---
## Phase 4.15b Key Findings

| Finding | Status |
|---------|--------|
| Gossip old (1987) | Confirmed |
| CW-Gossip novelty = ESP-NOW/packet-loss for TinyML role-classification | Defensible |
| Role auction mechanics old | Confirmed |
| Role auction defensible = budget-aware inference-head selection on shared backbone | Defensible |
| CW-Gossip strongest claim: 66.7% F1 at 20% loss vs 0% equal | N=3 only |
| AutoRoleMoE flash: 35.3KB ✓ | Verified |
| AutoRoleMoE LOSO +20.6% vs CNN1D_SMALL | Caveated: role differentiation UNVERIFIED |
| Firmware: 31B message, ESP-NOW budget OK | model_invoke/switch_role are TFLM stubs |
| 19 real regressions from `KeyError: 'channels'` | Fixed |

## Phase 4.16 GO CONDITIONAL Requirements

**Before board:**
1. CNN1D_SMALL .tflite / model_data artifact ready
2. TFLM invoke path confirmed real (not stub)
3. 2-node ESP-NOW smoke plan
4. Invoke latency confirmation plan

**Before paper:**
1. N=5/N=10 gossip ablation
2. Position-aware data pipeline validation
3. CBBA/static/auction baselines
4. Statistical significance (multiple seeds)

## Layer 0 Subagents (8 parallel)

| # | Subagent | Writes to |
|---|----------|-----------|
| A | CNN1D-TFLite-Artifact-Agent | `swarm_sense/export/`, `firmware/.../model_data/`, `docs/.../cnn1d_tflite/` |
| B | TFLM-Invoke-Path-Agent | `firmware/`, `docs/.../tflm_invoke/` |
| C | Gossip-N5N10-Ablation-Agent | `swarm_sense/gossip/`, `docs/.../gossip_ablation/` |
| D | RoleAuction-Baseline-Agent | `swarm_sense/roles/`, `swarm_sense/gossip/`, `docs/.../role_auction/` |
| E | AutoRoleMoE-DataPipeline-Agent | `swarm_sense/models/`, `swarm_sense/datasets/`, `docs/.../autorole_moe/` |
| F | Firmware-Board-Readiness-Agent | `firmware/`, `docs/.../board_readiness/` |
| G | TestHealth-Cleanup-Agent | `docs/.../test_health/`, `tests/` |
| H | Claim-Boundary-Docs-Agent | `docs/.../claim_boundary/`, `docs/planning/` |

## Layer 0 Start Time

2026-05-04T00:00 UTC