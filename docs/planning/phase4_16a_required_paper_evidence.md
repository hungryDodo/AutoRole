# Phase 4.16a Required Paper Evidence

**Date:** 2026-05-04
**Status:** ACTIVE — Priority experiments needed before submission

---

## Current Safe Claims

### 1. 31B Metadata Fits ESP-NOW 250B Budget
- **Claim:** `gossip_message_t` = 31 bytes = 12.4% of ESP-NOW 250B maximum payload
- **Evidence:** `role_auction.py` struct sizeof, Phase 4.15b measurement
- **Status:** SAFE — structural fact, no experiment required

### 2. CNN1D_SMALL Board-Proven
- **Claim:** CNN1D_SMALL at 38.6ms, 64KB arena, INT8, is board-proven production default
- **Evidence:** Phase 4.8 board results, Phase 4.10 real PAMAP2 validation
- **Status:** SAFE — measured on real hardware

### 3. Role Auction Converges in Simulation
- **Claim:** Role auction converges in 6.0 rounds (N=3 simulation, 10 runs)
- **Evidence:** Phase 4.15 simulation, 10 runs, all converged within 6 rounds
- **Status:** SAFE as simulation result — not yet validated on real hardware

### 4. AutoRoleMoE Flash Budget (35.3KB)
- **Claim:** SharedBackbone (33.75KB) + 1 RoleHead (1.55KB) = 35.30KB total
- **Evidence:** Computed from param count using INT8 quantization
- **Status:** SAFE as computed estimate — not yet board-validated for .tflite loading

### 5. CW-Gossip at 20% Packet Loss (N=3, Synthetic)
- **Claim:** CW-Gossip achieves 66.7% F1 at 20% packet loss vs 0% for equal-weight gossip
- **Evidence:** Phase 4.15 simulation, N=3, synthetic PAMAP2 data
- **Status:** SAFE as simulation result — explicit N=3, synthetic limitation stated

---

## What Experiments Strengthen Each Claim

### HIGH Priority (needed before submission)

| Priority | Claim | Experiment | Target | Why |
|----------|-------|------------|--------|-----|
| HIGH | CW-Gossip scales with N | CW-Gossip N=5/N=10 ablation | N=5, N=10, multiple seeds | N=3 only is insufficient for paper strength |
| HIGH | CW-Gossip real-world | Real ESP-NOW 2-node test | 2 ESP32-S3 boards, synthetic loss | Validates simulation on real hardware |
| HIGH | Role auction vs baselines | CBBA baseline comparison | Implement CBBA, compare convergence | Required before "auction is best" claim |
| HIGH | CNN1D artifact | CNN1D [100, 27] .tflite smoke | Real .tflite on ESP32-S3 | Required before any board test |
| MEDIUM | Role auction network effects | Role auction N=5/N=10 | N=5, N=10, multiple seeds | Generalizes beyond N=3 simulation |

### MEDIUM Priority (strengthen, not blocker)

| Priority | Claim | Experiment | Target | Why |
|----------|-------|------------|--------|-----|
| MEDIUM | Statistical significance | Multiple seeds (>=10) | 10+ seeds for key metrics | Required for "statistically significant" language |
| MEDIUM | Cross-dataset validation | MHEALTH LOSO F1 for AutoRoleMoE | MHEALTH LOSO F1 | Generalization claim support |
| MEDIUM | Energy measurement | Power meter on ESP32-S3 | Power TX/RX | Unblocks "energy saving" claim |
| MEDIUM | Position-aware pipeline | Per-position AutoRoleMoE training | 9-channel wrist-only, etc. | Validates role head specialization |
| LOW | Cross-dataset PAMAP2 | PAMAP2 with different preprocessing | LOSO F1 comparison | Architectural robustness |

---

## Priority Table

| # | Experiment | Priority | Duration | Depends On |
|---|------------|----------|----------|------------|
| 1 | CNN1D [100, 27] artifact generation (Windows) | HIGH | 2 hours | None |
| 2 | CW-Gossip N=5 ablation | HIGH | 4 hours | None |
| 3 | CW-Gossip N=10 ablation | HIGH | 4 hours | None |
| 4 | Single-node TFLM board test (Phase 4.16b) | HIGH | 4 hours | Item 1 |
| 5 | CBBA baseline implementation | HIGH | 8 hours | None |
| 6 | Real ESP-NOW 2-node test | MEDIUM | 8 hours | Transport impl |
| 7 | Statistical significance (>=10 seeds) | MEDIUM | 6 hours | None |
| 8 | Position-aware data pipeline | MEDIUM | 12 hours | None |
| 9 | Cross-dataset (MHEALTH) | LOW | 8 hours | None |
| 10 | Energy measurement | LOW | 4 hours | None |

---

## Claim Precision Quick Reference

### SAFE (use directly in paper)
```
- "31B metadata protocol fits within 250B ESP-NOW budget (12.4% utilization)."
- "CNN1D_SMALL runs at 38.6ms on ESP32-S3 (INT8, 64KB arena) — board-measured."
- "CW-Gossip maintains 66.7% F1 at 20% synthetic packet loss (N=3)."
- "AutoRoleMoE uses 35.3KB flash (computed) — 55% of CNN1D_SMALL arena."
- "Role auction converges in 6.0 rounds (N=3 simulation, 10 runs)."
```

### CONDITIONAL (must qualify in paper)
```
- "CW-Gossip shows robustness to packet loss in simulation" → add "(N=3, synthetic data)"
- "AutoRoleMoE achieves +20.6% relative LOSO F1 improvement over CNN1D_SMALL" → add "(PAMAP2, LOSO, one-fold-pilot)"
- "Role auction enables adaptive role selection" → add "(simulation, N=3)"
```

### NEVER in introduction
```
- "novel gossip protocol"
- "first auction-based role selection for TinyML"
- "optimal architecture"
- "proven energy savings"
- "validated in real-world swarm"
```
