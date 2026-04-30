# Phase 2.15 Parallel Worklog: Specialist Selection without Fusion

**Date**: 2026-04-28
**Status**: IN PROGRESS
**Branch**: from Phase 2.14 commit efde6c9

## Context

Phase 2.14 key finding: **oracle_best_node F1=0.9212 > no_comm F1=0.9056**
- Oracle gap = +0.0156 (+1.6%)
- This proves specialist selection CAN improve over no_comm
- But fusion (even selective) always hurts because it destroys sensor-specific information

**Phase 2.15 Core Hypothesis**: Replace fusion with pure specialist selection — for each sample, pick ONE node's prediction based on learned/calibrated reliability, not averaging.

## Phase 2.15 Tasks

| Task | Description | Status |
|------|-------------|--------|
| A | Specialist role analysis | PENDING |
| B | Implement specialist routers | PENDING |
| C | Phase 2.15 config | PENDING |
| D | Specialist routing runner | PENDING |
| E | Dry-run + execute | PENDING |
| F | Analysis + phase2_15_results.md | PENDING |
| G | Tests | PENDING |
| H | Documentation updates | PENDING |

## Agent Assignments

- **specialist-analysis-agent**: Task A (per-node/per-class analysis)
- **router-impl-agent**: Task B (implement routers.py)
- **experiment-agent**: Tasks C+D (config + runner)
- **docs-test-agent**: Tasks E+F+G+H (execute + analysis + tests + docs)

## Phase 2.15 Key Design

### What's Different from Phase 2.14

Phase 2.14: router decides "local OR fuse" — still doing fusion when triggered
Phase 2.15: router selects ONE node's prediction — NO FUSION EVER

### Specialist Routers (no fusion)

1. **per_class_reliability_router**: Use validation F1 per (node, class) as selection score
2. **calibrated_confidence_router**: Temperature-scaled confidence for better node selection
3. **margin_router_v2**: Select node with largest margin (top1 - top2 logits)
4. **validation_learned_router**: Grid-search rule router: score_i = a*conf + b*margin + c*reliability
5. **oracle_best_node**: Diagnostic — select node that produces correct prediction

### Key Metrics

- `selected_node_distribution`: % times each node is selected
- `role_entropy`: entropy of selected_node_distribution
- `specialist_purity`: for each node, how "specialized" it is to specific classes
- `oracle_gap`: oracle_best_node_f1 - no_comm_f1
- `bits_per_window`: only label + metadata, not full fusion

### Acceptance Criteria

1. All routers do ZERO fusion (pure selection only)
2. oracle_best_node achieves F1 > no_comm (expected: +1.6%)
3. Best deployable router approaches oracle gap
4. Selected node distribution shows specialization
5. 15+ tests pass
6. compileall clean

## Progress Log

### 2026-04-28

- [ ] Task A: Specialist role analysis
- [ ] Task B: Implement specialist routers
- [ ] Task C: Create phase2_15_config
- [ ] Task D: Implement specialist routing runner
- [ ] Task E: Dry-run + execute
- [ ] Task F: Analysis + phase2_15_results.md
- [ ] Task G: Tests
- [ ] Task H: Documentation updates
