# Phase 4.15b: Literature Review -- Role Auction / Task Allocation / CBBA

## 1. Comparison Table

| Work | Year | Method | Task Type | Communication | Dynamic Roles? | Resource-aware? | Difference from AutoRole |
|------|------|--------|-----------|---------------|----------------|-----------------|--------------------------|
| Choi et al. -- Consensus-Based Decentralized Auctions for Robust Task Allocation (IEEE T. Robotics 2009) | 2009 | CBBA (Consensus-Based Bundle Algorithm) | Spatial tasks (UAV surveillance, rendezvous) | Yes -- iterative consensus via broadcast | No (fixed agent capabilities) | No (fuel as cost, not resource budget) | CBBA assigns whole tasks to agents; AutoRole assigns inference-head *roles* within a shared model |
| Brunet et al. -- Consensus-Based Auction Approaches for Decentralized Task Assignment (AIAA 2008) | 2008 | CBBA variant, market-based auction | Multi-UAV task allocation | Yes -- bundle exchange and consensus | No | No | Same as above: CBBA is robot-as-worker, not role-within-model |
| Gerkey & Matarić -- A Formal Analysis of Task Allocation (IJRR 2004) | 2004 | Taxonomic analysis of task allocation problems (ST-MR-IA, etc.) | Broad survey | N/A | Categorization only | No | Classification framework; not an algorithm |
| Mosteo et al. -- Optimal role and position assignment in multi-robot formations (Auton. Robots 2017) | 2017 | Optimization-based role assignment | Formation control | No | Yes (optimal assignment per formation) | No | Assigns formation *positions* to homogeneous robots; no resource constraints, no shared backbone |
| Braquet & Bakolas -- Greedy Decentralized Auction-based Task Allocation (IFAC 2021) | 2021 | Greedy decentralized auction | Multi-UAV spatial tasks | Yes -- bilateral negotiation | No | No | Same class as CBBA: assigns spatial tasks to robots |
| Lv et al. -- Risk-aware Safe Control via Dynamic Responsibility Allocation (arXiv 2023) | 2023 | Dynamic responsibility allocation | Multi-agent safety | Depends on graph connectivity | Yes (dynamic reallocation) | Implicit (risk-aware) | Focuses on safety-critical responsibility shifting, not inference role assignment |
| Yin et al. -- Cooperative Task Allocation in Heterogeneous WSN (Int. J. Dist. Sensor Networks 2017) | 2017 | Auction-based task allocation | Wireless sensor network tasks | Yes -- sensor communication | No | Yes (energy-constrained nodes) | Energy-aware WSN allocation; tasks are *data processing tasks*, not TinyML inference-head selection on a shared backbone |
| Okhovvat & Sharifi -- Task allocation to actors in WSANs (ICC 2010) | 2010 | Queueing-theory-based allocation | Sensor-actor network tasks | Yes | No | Yes (energy + latency) | Same as above -- energy aware but spatially distributed robot/task problem |
| Choi & How -- Consensus-based planning with explicit communication models | 2009+ | CBBA with communication constraints | Any CBBA task | Explicitly models comm range | No | No | Adds comm modeling to CBBA but still task-to-robot assignment |
| Multi-agent reinforcement learning (survey papers 2020-2024) | 2020-2024 | MARL, centralized training/decentralized execution | Broad | Often requires comm during training | Emergent roles via learning | No (resource budgets not primary) | MARL learns policies; AutoRole *selects* pre-trained inference heads at runtime |

## 2. Is Role Auction Itself New?

**Yes and No.**

Auction mechanisms for task allocation are well-established (Gerkey & Matarić 2004, Choi et al. 2009, Brunet et al. 2008). The *mechanics* of role auction -- using a market mechanism to assign roles rather than whole tasks -- appear in multi-robot formation literature (Mosteo 2017) and multi-agent coordination literature.

However, *AutoRole's specific instantiation* -- where the "role" is a specialized TinyML inference head operating on a shared model backbone, with flash-budget and latency constraints per role, and where auctioning happens at the level of *which inference-head specialization to activate given a streaming input distribution* -- is NOT covered by any prior work.

Prior work auctions *whole tasks* to *whole robots*. AutoRole auctions *inference head specializations* within a *single model* on a *single device*, where the "bid" is a flash-budget and latency constraint, not a travel cost or fuel cost.

## 3. What is SPECIFICALLY New in AutoRole's Role Auction vs CBBA / Generic Auction?

The core novelty is the **unit of allocation** and the **constraint model**:

| Dimension | CBBA / Generic Auction | AutoRole Role Auction |
|-----------|------------------------|-----------------------|
| **What is allocated** | Whole tasks to whole robots | Inference-head *roles* to an input stream on a shared backbone |
| **Who bids** | Robots with heterogeneous capabilities | *Inference heads* with heterogeneous flash/latency footprints |
| **What they bid on** | Task reward minus travel cost | Flash budget consumption and inference latency |
| **Constraint type** | Spatial/temporal constraints (fuel, time windows) | Memory-flash budget hard constraint + latency budget soft constraint |
| **Communication required** | Yes -- consensus bundles | No communication required (centralized selection on one device) |
| **Dynamic rebidding trigger** | New tasks entering environment | Input distribution shift (concept drift) detected via inference head feedback |
| **Shared resource** | None (each robot executes its own tasks) | A *single model backbone* shared across all inference heads; roles compete for backbone access |
| **Role persistence** | Typically fixed once auction resolves | Roles may be active concurrently in a pipeline; not mutually exclusive |
| **Evaluation function** | Score/reward of task completion | Classification/regression accuracy on recent inference window |

The critical distinction: **AutoRole's auction operates on a *shared computational resource* (the backbone) with *budget constraints* (flash, latency) rather than on spatially distributed robots with fuel constraints.** The "winner" does not exclusive-own a resource; the role auction selects which inference head specialization to prioritize given the current input distribution and resource budget.

## 4. Mandatory Baselines to Compare Against

The following baselines are **mandatory**:

1. **CBBA (Choi et al. 2009 / Brunet et al. 2008)** -- The foundational decentralized auction algorithm. Must demonstrate that the role-auction problem is *not* reducible to CBBA and that CBBA fails when adapted. CBBA requires communication; AutoRole's scenario is single-device.

2. **Greedy Fixed Role Assignment (no auction)** -- Baseline where the "best" single inference head (by offline accuracy) is always selected. This is the naive competitor.

3. **Random Role Selection** -- Random activation of inference heads to establish lower bound.

4. **Oracle / Optimal** -- Upper bound computed by exhaustive search over role combinations given input window (even if infeasible in real-time, needed for normalization).

5. **Static Expert Ensemble** -- Pre-defined weighted ensemble of inference heads without dynamic role selection.

6. **MARL-based role assignment (e.g., MADDPG-based)** -- If communication is allowed between heads (via a central critic), this tests whether RL-based coordination outperforms auction-based selection.

7. **Sensor selection + model selection joint optimization** -- Where applicable: if there is a separate sensor-selection layer above the role-auction layer, a joint optimization baseline.

## 5. Is CBBA Relevant to AutoRole's Scenario?

**Partially relevant as a conceptual parent, but not directly applicable.**

CBBA is relevant in the following limited sense:
- The **auction mechanism structure** (bundle building, winner determination by score) is the closest prior art.
- The **consensus notion** (agents converge to a conflict-free assignment) provides a conceptual analogy.

CBBA is **not relevant** in the following critical sense:
- **Communication requirement**: CBBA fundamentally requires inter-agent communication to achieve consensus. AutoRole operates on a single device with no inter-robot communication.
- **Spatial dispatch**: CBBA tasks have spatial extents (robots must travel to tasks). AutoRole's input stream arrives at a fixed sensor; there is no spatial dispatch.
- **Mutual exclusivity**: CBBA assigns each task to exactly one robot. AutoRole's inference heads can operate concurrently in a pipeline on a shared backbone.
- **Objective**: CBBA maximizes total reward minus travel cost. AutoRole maximizes inference accuracy under flash/latency budgets.
- **Resource model**: CBBA does not model flash memory or embedding storage constraints. These are the core constraint type in AutoRole.

**Positioning**: AutoRole should be positioned as a *descendant* of CBBA's auction mechanism, but with a fundamentally different constraint model and communication structure. The paper should explicitly acknowledge CBBA as the foundational prior art while clearly differentiating on the dimensions above.

## 6. Positioning Role Auction as TinyML Inference-Role Assignment

The key framing: **AutoRole is not doing task allocation -- it is doing inference-mode selection under hardware constraints.**

Language to use:
- "Role auction" is a *mechanism* for dynamically selecting which specialized inference head to activate given the current input distribution and resource budget.
- The "roles" are *inference head specializations* (e.g., a low-flash wake-word detector vs. a high-accuracy keyword spotter), not robot roles in a multi-robot team.
- The "auction" is a *centralized, single-device* decision process that selects among competing role configurations based on a score function integrating recent inference accuracy and resource cost.
- This is **not** task allocation in the classical sense; it is **resource-constrained model selection** at runtime.

**Distinction from classical task allocation**:
- In classical task allocation, tasks exist in physical space and robots must travel to execute them.
- In AutoRole, *inputs* arrive in time; the "task" is to classify/regress on the current input window; the resource constraint is the flash budget of the selected inference head vs. the available memory.

**Why this framing holds**:
- The mathematical structure (score function, winner determination, rebidding) resembles auction theory, hence the name.
- But the *physics* of the problem -- single device, shared backbone, memory constraints -- is fundamentally different from multi-robot spatial coordination.

## 7. Key Differentiating Claim (Defensible)

**The defensible claim is not that "role auction is new" (auction mechanisms are old), but that:**

> **"Dynamic, budget-aware inference head selection via a role-auction mechanism enables energy-accuracy tradeoff optimization on TinyML devices with a shared model backbone, under flash and latency constraints, without requiring inter-device communication or retraining."**

More specifically, the claim can be broken into components:

1. **The problem is new**: Prior work on TinyML model selection assumes a *static* model or a *single* inference head. AutoRole introduces *dynamic role selection* among multiple pre-trained inference heads under explicit flash-budget and latency constraints.

2. **The mechanism is adapted**: CBBA's auction structure is adapted to the single-device, memory-constrained, communication-free setting. The adaptation (single-agent bundle construction, score function as accuracy-cost tradeoff, rebidding on concept drift) is non-trivial.

3. **The evaluation metric is new**: Prior task allocation work uses spatial metrics (travel distance, makespan). AutoRole uses inference accuracy + energy per inference + latency, measured on real TinyML hardware.

4. **Flash-budget role heads are not considered in any prior auction or task allocation work**: The flash-memory footprint of an inference head as a *hard constraint* on role activation, where multiple roles compete for the same fixed flash budget, is not present in any prior CBBA or multi-robot auction literature.

**Critical caveat for defensibility**: The claim must explicitly exclude pure MARL-based approaches if those approaches require training. If the contribution is specifically about the *auction mechanism adaptation* (not learning), then MARL baselines that require retraining are not direct competitors. The contribution is the *mechanism*, not the learning outcome.

---

## References (Key)

- Choi, H.-L., Brunet, L., and How, J. P. (2009). Consensus-Based Decentralized Auctions for Robust Task Allocation. IEEE Transactions on Robotics, 25(4), 912-926.
- Brunet, L., Choi, H.-L., and How, J. P. (2008). Consensus-Based Auction Approaches for Decentralized Task Assignment. AIAA Guidance, Navigation, and Control Conference.
- Gerkey, B. P., and Matarić, M. J. (2004). A Formal Analysis of Task Allocation in Multi-Robot Systems. International Journal of Robotics Research.
- Mosteo, A. R., Montijano, E., and Tardioli, D. (2017). Optimal Role and Position Assignment in Multi-Robot Freely Reachable Formations. Autonomous Robots.
- Braquet, M. and Bakolas, E. (2021). Greedy Decentralized Auction-based Task Allocation for Multi-Agent Systems. IFAC-PapersOnLine, 54(20), 675-680.
- Yin, X. et al. (2017). Cooperative Task Allocation in Heterogeneous Wireless Sensor Networks. Int. J. Distributed Sensor Networks.
- Okhovvat, M. and Sharifi, H. (2010). Task Allocation to Actors in Wireless Sensor Actor Networks. ICC proc.
- Lv, Y. et al. (2023). Risk-aware Safe Control for Decentralized Multi-agent Systems via Dynamic Responsibility Allocation. arXiv:2305.13467.