# Phase 4.16a: Safe Claims Boundary

**Date**: 2026-05-03
**Status**: ACTIVE — Priority experiments needed to strengthen claims

---

## Safe NOW (can state without qualification)

These claims are backed by structural facts, measured results, or code existence. No experiment needed.

### 1. 31B Metadata Fits ESP-NOW 250B Budget

**Claim**: gossip_message_t = 31 bytes = 12.4% of ESP-NOW 250B maximum payload.

**Evidence**: `role_auction.py` defines `gossip_message_t` struct; sizeof() computed at 31 bytes. 31/250 = 12.4%.

**Status**: SAFE — structural fact, no experiment required.

---

### 2. CW-Gossip Outperforms Equal-Weight Gossip at 20% Packet Loss (N=3, Synthetic)

**Claim**: CW-Gossip achieves 66.7% F1 at 20% packet loss vs 0% for equal-weight gossip.

**Evidence**: Phase 4.15 simulation with synthetic data, N=3, 3 seeds averaged.

**Status**: SAFE as simulation result — explicit N=3, synthetic data limitation stated. Not safe as "real ESP-NOW" claim.

---

### 3. CNN1D_SMALL is Board-Tested Production Default

**Claim**: CNN1D_SMALL at 38.6ms, 64KB arena, INT8, is the board-proven production default.

**Evidence**: Phase 4.8 board results, Phase 4.10 real PAMAP2 validation.

**Status**: SAFE — measured on real hardware.

---

### 4. Role Auction Mechanics Implemented in Simulation

**Claim**: Role auction converges in 6.0 rounds average (N=3, target <10).

**Evidence**: Phase 4.15 simulation — 10 runs, all converged within 6 rounds.

**Status**: SAFE as simulation result — not yet validated on real hardware.

---

### 5. AutoRoleMoE Flash Budget is Promising (35.3KB)

**Claim**: SharedBackbone (8,640 params / 33.75KB) + 1 RoleHead (396 params / 1.55KB) = 35.30KB total — 55% of CNN1D_SMALL's 64KB arena.

**Evidence**: Computed from param count using INT8 quantization (2 bytes/param).

**Status**: SAFE as computed estimate — not yet board-validated for .tflite loading.

---

## NOT SAFE YET (do not claim without qualification)

### Claims to AVOID in paper introduction:

| # | Claim | Why Unsafe |
|---|-------|------------|
| 1 | "gossip is novel" | Gossip is 1987 (Demers et al.); weighted gossip is 2006 (Boyd et al.) |
| 2 | "role auction is novel" | Auction algorithms predate AutoRole (2004+, CBBA 2008+) |
| 3 | "AutoRoleMoE is optimal" | Only one architecture sampled — no architecture search |
| 4 | "energy saving proven" | No power meter data — timing != energy |
| 5 | "real-world swarm robustness proven" | Only synthetic simulation — no real ESP-NOW multi-node test |
| 6 | "CW-Gossip dominates all modern baselines" | Only tested against equal-gossip — no modern baseline comparison |
| 7 | "role differentiation is validated" | PAMAP2 concat bug (27 channels not separated by position) makes role head specialization unverified |
| 8 | "AutoRoleMoE outperforms CNN1D_SMALL by 20.6%" | Valid as backbone architecture claim ONLY — NOT as role differentiation claim (PAMAP2 concat bug) |
| 9 | "position-aware specialization proven" | Pipeline doesn't support position-aware data loading |
| 10 | "CBBA compared" | Not done yet |

---

## Evidence Gaps and Priority Experiments

| Claim | Needed Evidence | Priority |
|-------|-----------------|----------|
| CW-Gossip packet loss robustness | N=5/N=10, real ESP-NOW 2-node test | HIGH |
| Role auction beats static/random | N=5, CBBA baseline comparison | HIGH |
| AutoRoleMoE backbone advantage | Position-aware pipeline validation | HIGH |
| Role head specialization | Separate position data training (not concat) | HIGH |
| ESP-NOW real-world performance | 2-node board test with real sensor data | HIGH |
| Statistical significance | Multiple seeds (>=10) for key claims | MEDIUM |

---

## Claim Precision Rules

### For submission-ready claims, use this language:

**SAFE (use directly)**:
- "CNN1D_SMALL runs at 38.6ms on ESP32-S3 (INT8, 64KB arena) — board-measured."
- "31B metadata protocol fits within 250B ESP-NOW budget (12.4% utilization)."
- "CW-Gossip maintains 66.7% F1 at 20% synthetic packet loss (N=3)."
- "AutoRoleMoE uses 35.3KB flash (computed) — 55% of CNN1D_SMALL arena."
- "Role auction converges in 6.0 rounds (N=3 simulation, 10 runs)."

**CONDITIONAL (must qualify)**:
- "CW-Gossip shows robustness to packet loss in simulation" — add "(N=3, synthetic data)"
- "AutoRoleMoE achieves +20.6% relative LOSO F1 improvement over CNN1D_SMALL" — add "(PAMAP2,LOSO,one-fold-pilot)"
- "Role auction enables adaptive role selection" — add "(simulation, N=3)"

**NEVER in introduction**:
- "novel gossip protocol"
- "first auction-based role selection for TinyML"
- "optimal architecture"
- "proven energy savings"
- "validated in real-world swarm"