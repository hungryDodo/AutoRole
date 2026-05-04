# Phase 4.15b Contribution Framing

## Section 1: UNSAFE Claims (do not make)

These claims either overstate novelty, lack evidence, or are easily rebutted:

### 1. "We invented gossip"
**Why unsafe:** Gossip protocols have been established for 30+ years, originating in distributed systems research in the 1990s. Any reviewer with a basic background in distributed computing will immediately challenge this. The claim exposes a fundamental misunderstanding of the field.

**Rebuttal exposure:** A reviewer can cite papers from Demers et al. (1988) on epidemic protocols, or more recent surveys on gossip-based distributed systems. The term "gossip" itself dates to the 1970s in telephone networks.

---

### 2. "AutoRoleMoE is optimal"
**Why unsafe:** Only a single architecture has been sampled and tested. No Neural Architecture Search (NAS) was performed, no comparative ablation across architectural choices was done beyond the CNN1D_SMALL baseline. "Optimal" requires proof of optimality over the design space.

**Rebuttal exposure:** A reviewer will ask "optimal compared to what?" and "over what search space?" Without NAS or systematic design-space exploration, this claim is indefensible. The current evidence only shows AutoRoleMoE outperforms one baseline.

---

### 3. "Energy saving proven"
**Why unsafe:** No energy measurement has been conducted -- neither on real hardware (ESP32 or equivalent) nor in simulation. The Flash budget characterization (35.3KB) does not translate directly to energy consumption, which depends on computation patterns, radio usage, and duty cycling.

**Rebuttal exposure:** Without actual Joules or mWh measurements, any energy claim is speculative. A reviewer will dismiss this as marketing language. Real energy savings require hardware instrumentation or at minimum a validated energy model.

---

### 4. "Role auction is new"
**Why unsafe:** Consensus-Based Auction Algorithms (CBBA) predate AutoRole by years (Pasl, 2016 and earlier distributed task allocation literature). Auction mechanisms for role assignment are well-studied in robotics and sensor networks.

**Rebuttal exposure:** A reviewer can cite the original CBBA papers or similar auction-based role assignment work. The novelty claim fails immediately upon first literature search.

---

### 5. "Decentralized inference fusion is novel"
**Why unsafe:** Distributed inference fusion has been studied extensively in wireless sensor networks, distributed AI, and federated learning. Gossip-based aggregation alone is a standard technique in federated learning (e.g., FedAvg variants).

**Rebuttal exposure:** Reviewers will point to papers on distributed inference fusion in WSNs (e.g., Chen et al., "Distributed Inference in Wireless Sensor Networks") and federated learning survey papers. The claim that no prior work exists is false.

---

### 6. "Backbone sharing is unique"
**Why unsafe:** Parameter sharing across tasks is a standard technique in multi-task learning (MTL), dating back to Caruana (1997). Shared feature extractors with task-specific heads are textbook MTL design patterns.

**Rebuttal exposure:** A reviewer will cite multi-task learning survey papers or classic works like Ruder (2017) on multi-task learning. The architectural pattern is well-established; what may be novel is the specific TinyML instantiation.

---

### 7. "TinyML swarm is novel"
**Why unsafe:** Several papers on distributed TinyML existed by 2024. For example, "TinyML at the edge" workshops and papers on distributed TinyML inference have been presented at venues like MLSys, TinyML Symposium, and ICML DistributedInference.

**Rebuttal exposure:** A reviewer will cite existing distributed TinyML work. Even if the specific combination is novel, claiming the overall research area is novel invites immediate dismissal.

---

## Section 2: POTENTIALLY SAFE Claims

### 1. Role-aware TinyML swarm architecture

**What evidence already supports it:**
- AutoRoleMoE works: backbone (8,640 params) + role head (396 params) = 35.3KB flash
- 31B message format fits within ESP-NOW 250B budget
- Role auction with margin-based yielding converges in ~6 rounds in simulation
- Architecture was designed with TinyML HW constraints as first-class requirements

**What additional evidence is needed:**
- Real multi-node test on actual ESP32 hardware (N=3 minimum)
- Position-aware data differentiation proof -- demonstrate that role heads learn meaningfully different features correlated with spatial position, not just different random initializations
- Demonstration that the role auction actually assigns nodes to correct roles in real deployment (not just simulation)

**How to strengthen it:**
- Run ablation: do role heads converge to different feature representations? (e.g., visualization of activations, or probe tasks showing role specialization)
- Show that the 35.3KB budget actually fits on target hardware with headroom
- Validate the 31B protocol over real ESP-NOW (not just simulation of message format)

---

### 2. Confidence-weighted gossip under packet loss

**What evidence already supports it:**
- N=3 simulation shows CW-Gossip achieves 66.7% F1 at 20% packet loss
- Equal-weight gossip collapses to 0% F1 at 20% packet loss under same conditions
- CW-Gossip theory supports K_upper=7 for N=3 ring topology
- The confidence-weighting mechanism is theoretically grounded in Metropolis-Hastings

**What additional evidence is needed:**
- N=5 and N=10 scaling results (does the advantage persist at larger N?)
- Real WiFi testbed results (not just simulation)
- Statistical significance testing (p-values, confidence intervals on F1 difference)
- K_upper generalization: does the bound hold for N>3 or different topologies?

**How to strengthen it:**
- Run Monte Carlo repetitions to establish confidence intervals
- Test on emulated real-world packet loss patterns (bursty loss vs random loss)
- Compare against multiple baselines beyond equal-weight gossip (e.g., stationary distribution-based gossip, geographic gossip)

---

### 3. Constrained 31B metadata protocol for ESP-NOW

**What evidence already supports it:**
- 31B gossip_message_t struct defined with role, confidence, gradient, position, timestamp, round_id fields
- Message format validated as ESP-NOW compatible (250B budget)
- Protocol designed around real inference metadata needs (role assignment + confidence + gradient)

**What additional evidence is needed:**
- Real ESP-NOW testbed demonstrating protocol works over actual radio
- Correlation study: does role_confidence actually correlate with inference accuracy in practice?
- Latency measurement: can the protocol maintain inference cadence under real radio conditions?

**How to strengthen it:**
- Demonstrate protocol robustness under interference and varying RSSI
- Show role_confidence is a useful proxy (not just present but actually correlated with model confidence calibration)

---

### 4. Shared-backbone + role-head Flash budget characterization

**What evidence already supports it:**
- Quantified: 35.3KB total (backbone 8,640 params + role head 396 params)
- Compared against CNN1D_SMALL at 64KB (AutoRoleMoE uses 55% of CNN1D_SMALL)
- Demonstrated that AutoRoleMoE LOSO F1=0.5535 vs CNN1D_SMALL F1=0.4588 (+20.6% relative)

**What additional evidence is needed:**
- Validation that role heads truly differentiate -- not just different random initializations that happened to learn different features
- Demonstrate on real hardware that the flash budget is respected (memory safety)
- Role head parameter count ablation: does performance degrade gracefully if we reduce role head size?

**How to strengthen it:**
- Conduct a proper ablation study: freeze shared backbone, retrain role heads from different random seeds, show performance variance is low (证明不是random init artifact)
- Demonstrate that role heads specialize to meaningfully different inputs (e.g., analyze activation patterns per role)

---

### 5. Hardware-aware design-space characterization for TinyML inference

**What evidence already supports it:**
- Phase 4.14 cost model exists and maps latency/arena tradeoff across architecture choices
- Board latency measurements have been taken for at least some architecture variants
- The design-space characterization accounts for TinyML-specific constraints (Flash, SRAM, radio)

**What additional evidence is needed:**
- More architecture variants tested and included in the characterization
- Stronger claim requires systematic sweep across backbone depth, width, head size
- Validation that the cost model predictions match real board measurements (error bars)

**How to strengthen it:**
- Publish the cost model with full design-space sweep data
- Demonstrate that the characterization can predict performance for an unseen architecture (generalization test)

---

## Section 3: Strongest Contribution

### Ranking of Potential Contributions

| Rank | Claim | Current Evidence Strength | Defensibility | Novelty vs Existing Work |
|------|-------|-------------------------|---------------|-------------------------|
| 1 | CW-Gossip under packet loss | **Strong** (quantitative N=3 ablation) | **High** (specific mechanism, measurable baseline comparison) | **High** (confidence-weighting under TinyML radio constraints is underexplored) |
| 2 | Constrained 31B protocol for ESP-NOW | **Moderate** (format defined, not tested on real HW) | **Moderate** (defensible if real HW test added) | **Moderate** (specific design choices are novel, not the concept) |
| 3 | Role-aware TinyML swarm architecture | **Moderate** (individual parts work, integration not tested) | **Moderate-High** (defensible if multi-node test added) | **Moderate** (specific combination claim, not individual parts) |
| 4 | Shared-backbone Flash budget characterization | **Moderate** (one baseline comparison, no role head differentiation proof) | **Moderate** (needs role head ablation to strengthen) | **Low** (parameter sharing is standard) |
| 5 | Hardware-aware design-space characterization | **Weak** (cost model exists but limited variants tested) | **Low** (needs more variants and validation) | **Low** (design-space characterization methodology is standard) |

### Why CW-Gossip under packet loss is the STRONGEST claim

1. **Strong quantitative evidence:** 66.7% vs 0% F1 at 20% packet loss is a dramatic, unambiguous difference. This is not a marginal improvement -- it is a qualitative difference in capability.

2. **Specific to TinyML/wireless context:** The claim is not just "CW-Gossip works" (gossip is old) but "confidence-weighted gossip maintains coherence under TinyML radio constraints where equal-weight gossip fails." This is a context-specific finding.

3. **Addresses a known failure mode:** Packet loss is a well-known Achilles heel of gossip consensus. Demonstrating that confidence-weighting specifically addresses this failure mode is a meaningful contribution to the gossip literature.

4. **Does not require architectural optimality:** Unlike claims about AutoRoleMoE being "optimal" or the architecture being "unique," this claim is about a specific mechanism (confidence weighting) and its specific effect (maintaining F1 under loss). No optimality claims are needed.

5. **Reproducible:** The N=3 simulation framework can be extended to N=5, N=10, and real hardware. The claim is falsifiable and incrementally strengthenable.

---

## Section 4: Required Evidence Matrix

| Claim | Required experiments | Current status | Priority | Estimated effort |
|-------|---------------------|----------------|----------|-----------------|
| CW-Gossip packet loss | N=5 simulation | Done: N=3 | **HIGH** | 1-2 days |
| CW-Gossip packet loss | N=10 simulation | NOT done | HIGH | 1-2 days |
| CW-Gossip packet loss | Real WiFi testbed | NOT done | HIGH | 1 week |
| CW-Gossip packet loss | Statistical significance (p-values, CIs) | NOT done | HIGH | 1 day |
| CW-Gossip packet loss | K_upper generalization (N>3, other topologies) | NOT done | MEDIUM | 1 week |
| Role differentiation | Position-aware data pipeline | NOT done | **HIGH** | 1 week |
| Role differentiation | Role head ablation (random seed variance) | NOT done | HIGH | 2-3 days |
| Role differentiation | Activation visualization per role | NOT done | MEDIUM | 2-3 days |
| Flash budget claim | Real board validation (fits in Flash) | NOT done | MEDIUM | 1 day |
| Flash budget claim | Role head size ablation | NOT done | MEDIUM | 2-3 days |
| Architecture claim | More architecture variants (cost model validation) | Partially done | MEDIUM | 1 week |
| Architecture claim | Cost model error quantification | NOT done | MEDIUM | 2-3 days |
| 31B protocol | Real ESP-NOW test | NOT done | HIGH | 1 week |
| 31B protocol | Role-confidence accuracy correlation study | NOT done | MEDIUM | 2-3 days |
| Full integration | Multi-node real test (N=3 on ESP32) | NOT done | **HIGH** | 2 weeks |

### Priority Summary

**HIGH priority (required before paper submission):**
- CW-Gossip: N=5, N=10 results, statistical significance
- Role differentiation: position-aware data pipeline + role head ablation
- 31B protocol: real ESP-NOW test

**MEDIUM priority (strengthen for camera-ready):**
- CW-Gossip: K_upper generalization, real WiFi testbed
- Flash budget: real board validation, role head size ablation
- Architecture: cost model validation with more variants

**LOW priority (future work / appendix):**
- Activation visualization per role
- Cost model error quantification
- Role-confidence accuracy correlation study (if time permits)

---

## Appendix: Claim Strength Decision Tree

Before making any claim in the paper, apply this decision tree:

```
Is the claim falsifiable?
  NO --> DO NOT MAKE
  YES --> Continue

Does the claim cite prior work correctly?
  NO --> FIX CITATIONS FIRST
  YES --> Continue

Does the claim require "first", "only", "optimal", or "unique"?
  YES --> REQUIRES STRONG EVIDENCE -- proceed only if evidence is overwhelming
  NO --> Continue

Is the claim specific to your system/algorithm?
  YES --> Check if mechanism is novel (not just system is novel)
  NO --> Continue

Does quantitative evidence support the claim?
  YES --> Make claim with confidence intervals
  NO --> DO NOT MAKE as primary claim -- can be mentioned as future work
```
