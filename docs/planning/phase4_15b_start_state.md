# Phase 4.15b Start State

**Branch:** `phase4.15b-novelty-baseline-audit`
**Created from:** `phase4.15-multinode-gossip-roleauction` (HEAD: `4d1784b`)
**Date:** 2026-05-04

---
## Phase 4.15 Summary

| Deliverable | Status |
|-------------|--------|
| AutoRoleMoE (SharedBackbone + RoleHead) | Done — 8,640 param backbone, 396 param head |
| CWGossipProtocol | Done — Metropolis-Hastings mixing, float16 quantization |
| Role auction (role_auction_round) | Done — margin-based yielding, avg 6.0 rounds convergence |
| 31B gossip_message_t | Done — firmware interface defined |
| N=3 CW-Gossip simulation | Done — F1=1.0, 20% packet loss: CW=66.7% vs Equal=0% |
| Phase 4.15 gossip tests | 5/5 pass |
| Full suite | 1048 passed, 105 failed (pre-existing) |

## Open Questions from Phase 4.15

1. **Gossip novelty**: Is confidence-weighted gossip itself novel, or just standard weighted gossip?
2. **Role auction novelty**: Is AutoRole's role auction distinct from CBBA/generic task allocation?
3. **Missing baselines**: What did we NOT compare against?
4. **AutoRoleMoE optimality**: Is it truly optimal or just one sampled design?
5. **Firmware readiness**: What is actually board-ready vs skeleton?
6. **Real node timing**: Should Phase 4.16 be real-node test now or after stronger ablation?

## Layer 0 Subagents (8 parallel)

| # | Subagent | Writes to |
|---|----------|-----------|
| A | Literature-Gossip-Agent | `docs/planning/phase4_15b_workstreams/literature_gossip/` |
| B | Literature-RoleAuction-Agent | `docs/planning/phase4_15b_workstreams/literature_role_auction/` |
| C | Baseline-Ablation-Agent | `swarm_sense/gossip/`, `swarm_sense/roles/`, `docs/planning/phase4_15b_workstreams/baseline_ablation/` |
| D | AutoRoleMoE-Validation-Agent | `swarm_sense/models/`, `swarm_sense/training/`, `docs/planning/phase4_15b_workstreams/autorole_moe_validation/` |
| E | Firmware-Feasibility-Agent | `firmware/`, `docs/planning/phase4_15b_workstreams/firmware_feasibility/` |
| F | TestHealth-Agent | `docs/planning/phase4_15b_workstreams/test_health/`, `tests/` |
| G | Contribution-Framing-Agent | `docs/planning/phase4_15b_workstreams/contribution_framing/` |
| H | RealNode-Experiment-Plan-Agent | `docs/planning/phase4_15b_workstreams/real_node_plan/` |

## Layer 0 Start Time

2026-05-04T00:00 UTC