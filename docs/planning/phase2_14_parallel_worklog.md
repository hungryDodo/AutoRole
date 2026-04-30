# Phase 2.14 Parallel Worklog: Selective Communication + Specialist Routing

**Date**: 2026-04-28
**Status**: IN PROGRESS
**Branch**: from Phase 2.13 commit 62c53db

## Context

Phase 2.13 proved: **unconditional consensus is harmful** for PAMAP2 / DS-CNN / 3-node / current synchronized gossip setting.
- R=0 (no communication) is optimal across all configurations
- logit-preserving consensus does NOT fix degradation
- self_residual provides marginal improvement (+0.06%) but still below R=0
- Both label_only and full_logits degrade ~1.4% from R=0 to R>0

**CORRECT conclusion framing**:
- Phase 2.13 did NOT prove "communication is useless"
- Phase 2.13 PROVED: "unconditional consensus is harmful in this setting"
- Root cause: forced mixing destroys per-node specialist representations
- This motivates selective communication and specialist routing

## Phase 2.14 Tasks

| Task | Description | Status |
|------|-------------|--------|
| A | Fix Phase 2.13 conclusion boundary in docs | PENDING |
| B | Define selective routing policies | PENDING |
| C | Implement selective communication runner | PENDING |
| D | Phase 2.14 config | PENDING |
| E | Dry-run + execute | PENDING |
| F | Analysis + phase2_14_results.md | PENDING |
| G | Tests | PENDING |
| H | Documentation updates | PENDING |

## Agent Assignments

- **router-design-agent**: Task B (routing policies)
- **oracle-analysis-agent**: Task B (oracle upper bounds)
- **implementation-agent**: Task C (runner implementation) + Task D (config)
- **docs-test-agent**: Task A (Phase 2.13 fix) + Task E (dry-run/execute) + Task F (analysis) + Task G (tests) + Task H (docs)

## Phase 2.14 Key Design

### Routing Policies (Task B)

1. **no_comm**: R=0 baseline — each node uses local prediction
2. **always_fuse**: Unconditional fusion (current baseline)
3. **confidence_router**: If best node confidence >= threshold → use it; else fuse
4. **margin_router**: If margin (top1 - top2 logits) >= threshold → local; else fuse
5. **disagreement_trigger**: If nodes agree → local; if disagree → fuse
6. **specialist_router**: Per-class reliability table — select best node per predicted class
7. **oracle_best_node**: Diagnostic — always use node most likely to be correct (upper bound)
8. **oracle_comm_decision**: Diagnostic — choose no_comm vs fuse per-sample for optimal result

### Key Metrics

- `communication_rate`: % samples that trigger fusion
- `oracle_gap`: oracle_best_node_f1 - no_comm_f1
- `selective_gain`: selective_f1 - always_fuse_f1
- `bits_saved`: reduction in communication bits vs always_fuse

### Acceptance Criteria

1. Oracle gap computed (oracle_best_node vs no_comm)
2. selective policies do NOT blindly fuse
3. communication_rate < 100% for selective policies
4. F1/bytes Pareto frontier computed
5. 15+ tests pass
6. compileall clean
7. phase2_14_results.md written

## Progress Log

### 2026-04-28

- [ ] Task A: Fix Phase 2.13 conclusion boundary
- [ ] Task B: Define routing policies
- [ ] Task C: Implement selective communication runner
- [ ] Task D: Create phase2_14_config
- [ ] Task E: Dry-run + execute
- [ ] Task F: Analysis + phase2_14_results.md
- [ ] Task G: Tests
- [ ] Task H: Documentation updates
