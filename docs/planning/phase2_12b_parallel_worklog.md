# Phase 2.12b Parallel Worklog — Policy Sensitivity + Role Oracle Ablation

**Date**: 2026-04-28
**Status**: IN PROGRESS
**Approach**: 4 parallel subagents + main thread coordination

## Context

- Phase 2.12 found that R=0 (no gossip) = F1=0.884 > R>0 F1=0.870
- All consensus policies (naive_average, confidence_weighted, reliability_weighted) produce IDENTICAL F1
- Node validation F1s: hand=0.892, chest=0.871, ankle=0.828 (node quality differs)
- Hypothesis: averaging introduces cross-sensor contamination, OR policy weighting is too weak

## Core Questions

1. Do weighted policies actually change weights/logits/predictions?
2. Is the policy too weak (margin too large to change argmax)?
3. Can oracle/hard role policies recover R=0 performance?
4. Root cause: weak-node dilution? over-mixing? cross-sensor mismatch? policy too weak?

## 4 Parallel Subagents

### Agent 1: policy-sensitivity-agent
**Task**: Policy Sensitivity Audit - check if policies change weights/logits/predictions

### Agent 2: oracle-role-agent
**Task**: Implement hard role / oracle / self-residual ablation policies

### Agent 3: experiment-agent
**Task**: Run Phase 2.12b pilot + analysis

### Agent 4: docs-test-agent
**Task**: Tests, documentation, planning updates

## Constraints
- datasets/ read-only
- No hardcoded absolute paths
- Output to /tmp only
- No artifacts committed
- Small-scale pilot (2048 train, 1024 test, 5 epochs)
- DSCNN on PAMAP2

## Tasks

### Task A: Policy Sensitivity Audit (policy-sensitivity-agent)
- Create docs/planning/phase2_12b_policy_sensitivity_audit.md
- Track weight distribution per policy (min/max/mean/std/entropy/effective_speakers)
- Track prediction disagreement rate between policies
- Track margin changes vs R=0

### Task B: Oracle/Hard Role Ablations (oracle-role-agent)
Implement in simulator.py and run.py:
1. oracle_best_node — use best node's prediction (diagnostic only)
2. hard_top1_reliability — only best node's logits
3. hard_top2_reliability — top-2 nodes' logits
4. self_residual_average — alpha-weighted self + neighbor mix
5. no_mix_forwarding — placeholder

### Task C: Tests (docs-test-agent)
- Create tests/test_role_policy_sensitivity.py
- Synthetic tests for:
  - hard_top1_reliability isolates best node
  - self_residual alpha sweep shows R=0-like behavior at low alpha
  - oracle_best_node >= single_best
  - weight metrics computed correctly

### Task D: Phase 2.12b Config (experiment-agent)
- Create swarm_sense/experiments/configs/phase2_12b_policy_sensitivity.yaml
- Pilot subset: naive, reliability_weighted, hard_top1, self_residual alpha=0.25/0.5/1.0, oracle_best_node

### Task E: Dry-run + Execute (experiment-agent)

### Task F: Analysis (experiment-agent)
- Create docs/planning/phase2_12b_results.md
- CSV outputs: policy_comparison.csv, alpha_sweep.csv, weight_stats.csv

### Task G: Tests + Docs (docs-test-agent)
- compileall + pytest

### Task H: Documentation Updates
- Update current_task.md, progress.md, findings.md

## Acceptance Criteria
1. Policy sensitivity audit doc exists with weight metrics
2. Hard role / oracle / self-residual policies implemented (at least partially)
3. Synthetic tests pass
4. Dry-run passes
5. Execute pilot passes
6. phase2_12b_results.md exists
7. compileall + pytest pass
8. No datasets/ writes, no hardcoded paths
