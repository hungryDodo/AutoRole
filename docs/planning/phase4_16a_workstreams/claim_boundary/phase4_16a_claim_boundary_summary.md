# Phase 4.16a: Claim Boundary Summary

**Date**: 2026-05-03

---

## Top 3 Safe Claims for Paper Abstract

1. **31-byte metadata protocol fits 250-byte ESP-NOW payload (12.4% utilization)** — structural fact from struct sizeof, confirmed by Phase 4.15b. Enables gossip-based role negotiation within existing ESP-NOW budget.

2. **CW-Gossip maintains 66.7% F1 under 20% synthetic packet loss vs 0% for equal-weight gossip (N=3)** — Phase 4.15 simulation result. Names the mechanism (Confidence-Weighted Gossip) and quantifies the robustness advantage.

3. **AutoRoleMoE shared backbone + role head architecture uses 35.3KB flash (computed) — 55% of CNN1D_SMALL arena** — computed from param count. Enables multi-role inference on flash-constrained MCU.

---

## Top 3 Claims to AVOID in Introduction

1. **"gossip is novel"** — gossip protocols date to Demers et al. 1987. Claim only CW-Gossip novelty (ESP-NOW packet loss robustness).

2. **"AutoRoleMoE outperforms CNN1D_SMALL by 20.6%"** — this is only valid as a backbone architecture claim (LOSO F1 0.5535 vs 0.4588), NOT as role differentiation proof. PAMAP2 channels are concatenated (27-channel block, not per-position), so role heads may not actually specialize.

3. **"role auction is novel"** — auction-based allocation predates AutoRole by decades. Only claim: "inference-head selection under flash/latency constraints for shared-backbone TinyML."

---

## Reviewer Challenges and Defenses

### Challenge 1: "CW-Gossip only tested on synthetic data with N=3"
**Defense**: Acknowledge limitation explicitly. Frame as "simulation-validated mechanism" — the packet loss robustness mechanism is real; scale and real-data validation is future work. Quote K_upper convergence bound (7 rounds for N=3 ring) as theoretical grounding.

**Safe language**: "CW-Gossip achieves 66.7% F1 at 20% packet loss in simulation (N=3, synthetic PAMAP2 data). Theoretical convergence bound: K_upper=7 rounds for N=3 ring topology."

---

### Challenge 2: "AutoRoleMoE +20.6% is not validated role differentiation"
**Defense**: The PAMAP2 pipeline concatenates all 27 positions into a single channel block. Role heads receive the same concatenated input — they cannot specialize by position. The +20.6% is a backbone architecture result, not a role differentiation result. Must be framed as "shared backbone reduces parameters vs separate models" not "role heads specialize."

**Safe language**: "AutoRoleMoE backbone achieves +20.6% LOSO F1 relative improvement over single-model CNN1D_SMALL. Role head specialization requires position-aware data loading (future work)."

---

### Challenge 3: "Role auction not compared to baselines (CBBA, random, static)"
**Defense**: Role auction is compared against static assignment in simulation (6.0 rounds convergence, margin rule prevents thrashing). CBBA comparison has not been done. Do not claim superiority over CBBA.

**Safe language**: "Role auction converges in 6.0 rounds (N=3 simulation, 10 runs) vs static role assignment baseline. CBBA comparison deferred to future work."

---

### Challenge 4: "CNN1D_SMALL is only tested on PAMAP2, not real ESP32-S3 sensor data"
**Defense**: Board-proven at 38.6ms, INT8, 64KB arena (Phase 4.8 Windows characterization). Real UART sensor injection is Phase 4.13 next step.

**Safe language**: "CNN1D_SMALL is board-proven on ESP32-S3 (38.6ms, INT8, 64KB arena). Real sensor data validation is next-step (Phase 4.13)."

---

## Priority Experiments to Strengthen Claims

### HIGH Priority (needed before submission)

| # | Experiment | Target | Why |
|---|------------|--------|-----|
| 1 | CW-Gossip N=5/N=10 ablation | N=5, N=10, multiple seeds | Current N=3 insufficient for paper strength |
| 2 | Real ESP-NOW 2-node CW-Gossip test | 2 ESP32-S3 boards, synthetic packet loss injection | Validates simulation result on real hardware |
| 3 | Role auction vs CBBA baseline | Implement CBBA, compare convergence | Required before any "auction is best" claim |
| 4 | Position-aware AutoRoleMoE training | Per-position separate input for role heads | Unblocks role differentiation claim |
| 5 | CNN1D_SMALL .tflite board smoke | Real .tflite on ESP32-S3 | Required before Phase 4.16 real-node test |

### MEDIUM Priority (strengthen, not blocker)

| # | Experiment | Target | Why |
|---|------------|--------|-----|
| 6 | Statistical significance (>=10 seeds) | 10+ seeds for key metrics | Required for "statistically significant" language |
| 7 | Cross-dataset validation (MHEALTH) | MHEALTH LOSO F1 for AutoRoleMoE | Generalization claim support |
| 8 | Energy measurement | Power meter on ESP32-S3 TX/RX | Unblocks "energy saving" claim |

---

## Claim Precision Quick Reference

```
SAFE (no qualification needed):
  - "31B protocol fits ESP-NOW 250B budget (12.4%)"
  - "CNN1D_SMALL board-proven at 38.6ms, 64KB arena"
  - "Role auction converges 6.0 rounds (N=3 sim, 10 runs)"
  - "AutoRoleMoE 35.3KB computed flash budget"

CONDITIONAL (must add qualifier):
  - "CW-Gossip 66.7% F1 at 20% loss" → + "(N=3, synthetic)"
  - "AutoRoleMoE +20.6% LOSO F1" → + "(one-fold pilot, PAMAP2)"
  - "Role auction adaptive" → + "(simulation, N=3)"

NEVER in introduction:
  - "novel gossip protocol"
  - "first auction-based role selection"
  - "optimal AutoRoleMoE"
  - "proven energy savings"
  - "real-world swarm validated"
```