# Phase 4.15b Reconciled Claims

**Date**: 2026-05-03
**Phase**: 4.15b — Layer 1 Integration Synthesis

## Q1: Is gossip itself a contribution?

**NO.** Gossip protocols have been established since Demers et al. 1987. Weighted gossip (Boyd et al. 2006) is also well-established. The basic gossip mechanism cannot be claimed as novel.

**What CAN be claimed**: The specific combination of gossip with role-classification metadata for TinyML inference coordination on ESP-NOW, with explicit packet loss robustness characterization.

## Q2: What IS new about CW-Gossip?

**CW-Gossip novelty = ESP-NOW packet loss robustness for TinyML inference role gossip.**

Specifically:
- CW-Gossip maintains 66.7% F1 at 20% packet loss vs 0% for equal-weight gossip
- This is measured on a real TinyML inference task (PAMAP2 HAR)
- The confidence-weighted gossip combines role metadata (31 bytes) with inference results
- No prior published work on TinyML gossip for inference role coordination on ESP-NOW was found

**Evidence**: N=3 ablation (6 packet loss levels × 20 seeds = 120 configurations) shows CW-Gossip beats equal-weight at 20% packet loss.

**Limitation**: N=3 only. N=5/N=10 needed for full paper claim.

## Q3: Is role auction a contribution?

**PARTIALLY.** Role auction mechanics are NOT new (CBBA 2008+, auction algorithms 2004+).

**AutoRole's defensible novel contribution**: Dynamic budget-aware inference-head selection via role auction for TinyML shared-backbone architectures.

The specific novelty is:
1. **Unit of allocation**: Inference-head roles (not task-level)
2. **Constraint model**: Flash storage + latency constraints (not communication bandwidth)
3. **Setting**: Communication-free single-device (not distributed multi-agent)

**What is NOT novel**:
- General auction mechanics
- CBBA or variants
- Task allocation frameworks

## Q4: What baselines are required?

**Mandatory baselines for paper**:

| Baseline | Purpose | Status |
|----------|---------|--------|
| Equal-weight gossip | Verify confidence-weighting helps | N=3 done; N=5/N=10 needed |
| Best-single-node | Verify multi-node helps | Implemented |
| Majority vote | Verify gossip is better than simple voting | Implemented |
| Confidence-disabled CW-Gossip | Verify role-awareness helps | Implemented |
| CBBA | Verify custom auction beats standard | NOT done |
| Oracle | Upper bound reference | Implemented |

## Q5: Is AutoRoleMoE validated?

**PARTIALLY.**

**What IS validated**:
- Flash budget: 35.30KB for 1 head (55% of CNN1D_SMALL's 64KB)
- Parameter count: 9,036 params (vs 7× CNN1D_SMALL at 42,868)
- LOSO F1: 0.5535 ± 0.1062 vs CNN1D_SMALL 0.4588 (+20.6% relative)

**What is NOT validated**:
- Role differentiation: PAMAP2 concatenates all positions into 27 channels — the role heads may not actually specialize
- High variance: ±0.1062 std dev means the +20.6% improvement may not be statistically significant
- Single LOSO run: Needs multiple runs to confirm

**Critical gap**: Role differentiation claim requires position-aware data pipeline (separate hand/chest/ankle channels).

## Q6: Does Phase 4.15 prove enough for paper claim?

**NOT YET.**

**Strongest claim (CW-Gossip packet loss)**:
- Current evidence: N=3 ablation shows 66.7% vs 0% at 20% loss
- Required: N=5/N=10 + real WiFi test (not simulated packet loss)
- Status: Promising but insufficient for paper-strength claim

**Flash budget claim**: VERIFIED (31B message, 12.4% ESP-NOW budget, 5.5×/29× partition margins)

**Role differentiation claim**: NOT VERIFIED (role heads may not actually specialize)

**AutoRoleMoE accuracy claim**: PARTIALLY (LOSO F1 improvement exists but high variance + role differentiation unverified)

## Q7: What claims are currently safe?

| Claim | Evidence Level | Safe for Paper? |
|-------|---------------|-----------------|
| CW-Gossip packet loss (N=3) | Moderate | Conditionally (N=5/N=10 needed) |
| Flash budget (31B protocol) | Strong | YES |
| ESP-NOW budget (12.4%) | Strong | YES |
| Partition margins (5.5×/29×) | Strong | YES |
| AutoRoleMoE LOSO F1 improvement | Weak (high variance) | Conditionally |
| Role differentiation | NOT VERIFIED | NO |
| Equal-gossip ablation | Moderate (N=3) | Conditionally |

## Q8: What must be done before real nodes?

**P0 Prerequisites (blocking)**:
1. **CNN1D_SMALL .tflite conversion**: Must have a working .tflite for board smoke
2. **TFLM integration**: autorole_model.h and autorole_memory.h stubs must be replaced with real TFLM code

**P1 Prerequisites (important but not blocking)**:
1. UART injection for real sensor data
2. ESP-NOW round-trip test
3. PSRAM arena characterization

**Separation of concerns**: Board smoke results are separate from paper claims. Paper claims require simulation ablation + theoretical analysis; board results demonstrate feasibility.

## Q9: What must be done before paper?

**HIGH PRIORITY**:
1. **N=5/N=10 gossip sweep**: Strengthens CW-Gossip packet loss claim
2. **Position-aware data pipeline**: Verifies role differentiation (critical for AutoRoleMoE claim)
3. **Fix 19 regression tests**: DONE (generate_candidates.py bug fixed)
4. **CBBA baseline**: Implement for completeness

**MEDIUM PRIORITY**:
1. Real WiFi CW-Gossip test (not simulated packet loss)
2. AutoRoleMoE multiple LOSO runs (reduce variance)
3. Role switch timing characterization

## Summary: Claim Status

```
SAFE (can claim now):
- 31B gossip metadata protocol for ESP-NOW
- 12.4% ESP-NOW budget utilization
- 5.5× backbone / 29× role-head partition margins
- CW-Gossip simulation at N=3 (with caveat: N=5/N=10 strengthens)

CONDITIONALLY SAFE (with caveats):
- CW-Gossip packet loss robustness (needs N=5/N=10)
- AutoRoleMoE accuracy improvement (needs lower variance, role differentiation verified)

NOT YET SAFE:
- Role differentiation (PAMAP2 concatenates positions — needs position-aware pipeline)
- Role auction novelty (needs explicit CBBA comparison)
- Gossip convergence bound (theory done, empirical validation pending)
```

## Recommendations

1. **Focus paper claim on CW-Gossip packet loss robustness**: This is the strongest backed claim with experimental evidence
2. **Frame AutoRoleMoE as preliminary**: The +20.6% LOSO improvement is promising but needs variance reduction and role differentiation verification
3. **Include flash budget characterization as a key contribution**: 31B / 12.4% / partition margins are solid hardware contributions
4. **Avoid claiming role auction novelty**: Frame as "budget-aware inference-head selection" not "novel role auction"
5. **Do not claim gossip optimality**: The theory proves convergence, not optimality
