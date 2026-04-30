# Phase 2.17 Parallel Worklog: Literature-Guided Router Zoo + Learned Specialist Router

**Date**: 2026-04-28
**Status**: IN PROGRESS
**Branch**: from Phase 2.16 commit 63ec23b

## Context

Phase 2.16 key findings:
- margin_router_v2_t0.3: mean F1=0.8513, std=0.032 (not fully stable)
- oracle_best_node: mean F1=0.9014 (5-11pp above no_comm)
- Router ranking stable: oracle > margin_t0.3 ≈ always_fuse > per_class > no_comm
- chest never best for any class; hand dominates 11/12 classes
- Activity-specific role emergence: NOT supported
- no_comm has highest variance (std=0.0947) — unreliable baseline

Phase 2.17 goal: Build a Router Zoo with multiple router families and implement learnable routers to close the oracle gap.

## Phase 2.17 Tasks

| Task | Description | Status |
|------|-------------|--------|
| A | Router literature + method map | **COMPLETED** ✅ |
| B | Router feature extraction | PENDING |
| C | learned_linear_router | PENDING |
| D | learned_rule_grid_router | PENDING |
| E | tiny_mlp_router (optional) | PENDING |
| F | Phase 2.17 config | PENDING |
| G | Dry-run + execute | PENDING |
| H | Analysis + phase2_17_results.md | PENDING |
| I | Tests | PENDING |
| J | Documentation updates | PENDING |

## Agent Assignments

- **router-literature-agent**: Task A (method map)
- **learned-router-agent**: Tasks B + C + D + E (features + learned routers)
- **experiment-agent**: Task F + G (config + execute)
- **docs-test-agent**: Tasks H + I + J (analysis + tests + docs)

## Router Method Map Structure

### Router Families

1. **Rule-Based Routers** (no training, deterministic)
   - no_comm: always node 0
   - always_fuse: average logits
   - margin_router_v2: pick node with largest top1-top2 prob
   - calibrated_confidence_router: temperature-scaled softmax confidence
   - entropy_router: pick node with lowest prediction entropy

2. **Reliability-Based Routers** (validation set statistics)
   - global_reliability_router: pick node with highest overall val F1
   - per_class_reliability_router: pick node with highest val F1 for predicted class
   - oracle_best_node: diagnostic upper bound

3. **Learned Linear Routers** (simple weighted sum)
   - learned_linear_router: score_i = w^T feature_i, train on validation
   - learned_rule_grid_router: grid search over a,b,c,d weights

4. **Learned Non-Linear Routers** (MLP/tiny models)
   - tiny_mlp_router: 1-hidden-layer MLP on features → node scores

5. **Mixture-of-Experts Style** (softmax gating)
   - moe_softmax_gate: learned gate over nodes

6. **Budget-Aware Staged Routers** (communication cost conditioning)
   - budget_gated_router: if budget < threshold → no_comm else → best router

## Key Features to Extract Per Node

- confidence: max softmax prob
- margin: top1_prob - top2_prob
- entropy: -sum(p * log2(p))
- per_class_reliability: node's val F1 for predicted class
- global_reliability: node's val macro-F1
- node_id: one-hot or index
- sensor_name: categorical (hand/chest/ankle)

## Phase 2.17 Pilot Config

```yaml
experiment:
  data_path: /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz
  model: dscnn
  num_nodes: 3
  epochs: 5
  limit_train_samples: 2048
  limit_test_samples: 1024
  seeds: [0, 1, 2]
  routers:
    - no_comm
    - always_fuse
    - margin_router_v2
    - per_class_reliability_router
    - calibrated_confidence_router
    - learned_rule_grid_router
    - learned_linear_router
    - oracle_best_node
  margin_thresholds: [0.2, 0.3]
  normalize: zscore
  split_mode: window_random
  class_weight: balanced
  representation: full_logits
  out_dir: /tmp/phase2_17_router_zoo
```

## Acceptance Criteria

1. Router method map document exists
2. Feature extraction module exists (features.py)
3. learned_rule_grid_router implemented and trainable on validation
4. learned_linear_router implemented and trainable on validation
5. All routers produce valid F1 (no NaN)
6. Results include: F1, bits, node distribution, role entropy, specialist purity, oracle gap
7. 240+ tests pass, compileall clean
8. No datasets/ writes, no hardcoded paths