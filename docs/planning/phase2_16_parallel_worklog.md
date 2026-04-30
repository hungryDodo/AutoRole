# Phase 2.16 Router Stability + Role Interpretability

**Date**: 2026-04-28
**Config**: `swarm_sense/experiments/configs/phase2_16_router_stability.yaml`

## Pilot Configuration

```yaml
experiment:
  data_path: /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz
  model: dscnn
  num_nodes: 3
  epochs: [3, 5]
  limit_train_samples: [1024, 2048]
  limit_test_samples: [512, 1024]
  seeds: [0, 1, 2]
  routers:
    - no_comm
    - always_fuse
    - margin_router_v2
    - per_class_reliability_router
    - oracle_best_node
  margin_thresholds: [0.2, 0.3, 0.4]
  normalize: zscore
  split_mode: window_random
  class_weight: balanced
  representation: full_logits
  out_dir: /tmp/phase2_16_router_stability
```

## Full Sweep Configuration (if pilot completes fast)

```yaml
experiment:
  data_path: /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz
  model: dscnn
  num_nodes: 3
  epochs: [3, 5, 10]
  limit_train_samples: [512, 1024, 2048]
  limit_test_samples: [512, 1024]
  seeds: [0, 1, 2, 3, 4]
  routers:
    - no_comm
    - always_fuse
    - margin_router_v2
    - per_class_reliability_router
    - calibrated_confidence_router
    - oracle_best_node
  margin_thresholds: [0.1, 0.2, 0.3, 0.4, 0.5]
  confidence_thresholds: [0.5, 0.7, 0.9]
  normalize: zscore
  split_mode: window_random
  class_weight: balanced
  representation: full_logits
  out_dir: /tmp/phase2_16_router_stability_full
```

## Key Metrics to Compute

1. **Seed variance**: mean_f1 / std_f1 across seeds per (router, threshold, epoch, sample_size)
2. **Threshold stability**: F1 variance across margin thresholds
3. **Router ranking stability**: Rank of each router across seeds
4. **Role entropy**: entropy of selected_node_distribution
5. **Specialist purity**: per-node per-class specialization
6. **Class-node contingency**: which classes route to which nodes
7. **Gap to oracle / no_comm**: stability of gaps
8. **Communication bits**: node ID only = ceil(log2(3)) = 2 bits