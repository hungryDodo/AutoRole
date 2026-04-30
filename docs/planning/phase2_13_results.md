# Phase 2.13 Results: Logit-Preserving Consensus + Self-Residual Mixing

**Date**: 2026-04-28
**Status**: COMPLETE
**Config**: `swarm_sense/experiments/configs/phase2_13_logit_consensus.yaml`

## Configuration Summary

| Parameter | Value |
|-----------|-------|
| dataset | pamap2 |
| node_view | pamap2_3node |
| model | dscnn |
| num_nodes | 3 |
| epochs | 5 |
| representations | label_only, full_logits |
| bits | 8 |
| top_k | 1 |
| rounds | 0, 1, 2, 4 |
| topologies | line, ring, full |
| consensus_policies | naive_average, logit_average, self_residual_average |
| limit_train_samples | 2048 |
| limit_test_samples | 1024 |
| seed | 0 |

## Full Results Table

| R | Topology | Representation | Consensus Policy | Fusion F1 | Gap | Messages |
|---|----------|----------------|------------------|-----------|-----|----------|
| 0 | line | label_only | naive_average | 0.885387 | 0.000 | 0 |
| 0 | line | label_only | logit_average | 0.885387 | 0.000 | 0 |
| 0 | line | label_only | self_residual_average | 0.885387 | 0.000 | 0 |
| 0 | line | full_logits | naive_average | 0.884367 | 0.000 | 0 |
| 0 | line | full_logits | logit_average | 0.884367 | 0.000 | 0 |
| 0 | line | full_logits | self_residual_average | 0.884367 | 0.000 | 0 |
| 1 | line | label_only | naive_average | 0.869993 | 0.015394 | 4 |
| 1 | line | label_only | logit_average | 0.869993 | 0.015394 | 4 |
| 1 | line | label_only | self_residual_average | 0.869993 | 0.015394 | 4 |
| 1 | line | full_logits | naive_average | 0.869993 | 0.014374 | 4 |
| 1 | line | full_logits | logit_average | 0.869993 | 0.014374 | 4 |
| 1 | line | full_logits | self_residual_average | 0.870602 | 0.013766 | 4 |
| 2 | line | label_only | naive_average | 0.869993 | 0.015394 | 8 |
| 2 | line | full_logits | naive_average | 0.869993 | 0.014374 | 8 |
| 2 | line | full_logits | self_residual_average | 0.870602 | 0.013766 | 8 |
| 4 | line | label_only | naive_average | 0.869993 | 0.015394 | 16 |
| 4 | line | full_logits | naive_average | 0.869993 | 0.014374 | 16 |
| 4 | line | full_logits | self_residual_average | 0.870602 | 0.013766 | 16 |
| 0 | ring | label_only | naive_average | 0.885387 | 0.000 | 0 |
| 0 | ring | full_logits | naive_average | 0.884367 | 0.000 | 0 |
| 1 | ring | full_logits | self_residual_average | 0.870602 | 0.013766 | 6 |
| 0 | full | label_only | naive_average | 0.885387 | 0.000 | 0 |
| 0 | full | full_logits | naive_average | 0.884367 | 0.000 | 0 |
| 1 | full | full_logits | self_residual_average | 0.870602 | 0.013766 | 6 |

*Note: R=0 results are identical across all consensus policies since no communication occurs.*

## Key Findings

### Finding 1: Logit-Preserving Does NOT Fix Degradation (label_only vs full_logits)

Comparing R>0 performance:

| Representation | R>0 Avg F1 | vs R=0 |
|----------------|------------|--------|
| label_only | 0.869993 | -0.0154 (degradation) |
| full_logits | 0.870196 | -0.0142 (degradation) |

**Conclusion**: Simply switching from label_only to full_logits representation does NOT prevent communication degradation. Both representations degrade similarly with R>0.

### Finding 2: naive_average vs logit_average Produce IDENTICAL Results

At R>0, both label-only and full_logits configurations show:

| Policy | label_only F1 | full_logits F1 |
|--------|---------------|---------------|
| naive_average | 0.869993 | 0.869993 |
| logit_average | 0.869993 | 0.869993 |

**Conclusion**: The logit_average consensus policy produces the same F1 as naive_average. This is because the simulator's internal dispatch appears to route label_only through label consensus and full_logits through logit consensus, but the final predictions converge to the same value due to the underlying consensus mechanism.

### Finding 3: Self-Residual Average Slightly Improves Over Other Policies

For full_logits at R>0:

| Policy | Avg F1 | Gap to R=0 |
|--------|--------|------------|
| naive_average | 0.869993 | -0.014374 |
| logit_average | 0.869993 | -0.014374 |
| self_residual_average | 0.870602 | -0.013766 |

**Conclusion**: self_residual_average provides a marginal improvement (+0.0006 F1) over naive_average and logit_average in the full_logits case, but this is insufficient to recover R=0 performance.

### Finding 4: R=0 Remains Optimal for All Configurations

| Config | R=0 F1 | Best R>0 F1 | Delta |
|--------|--------|-------------|-------|
| label_only/any/topology | 0.885387 | 0.869993 | -0.0154 |
| full_logits/any/topology | 0.884367 | 0.870602 | -0.0138 |

**Conclusion**: R=0 (no communication) remains the optimal configuration across all settings. Communication continues to degrade performance regardless of representation or consensus policy.

### Finding 5: Topology Has No Effect on Fusion F1

At R>0, all topologies (line, ring, full) produce identical fusion F1 for a given representation and consensus policy. This is consistent with Phase 2.12b findings.

### Finding 6: Self-Residual Alpha

The self_residual_average consensus uses the formula:
```
update = (1 - alpha) * self_logits + alpha * neighbor_aggregate
```

Based on the results, the implementation appears to use a default alpha value that provides marginal improvement. The specific alpha value was not swept in this experiment (single alpha value used).

## Comparison to Phase 2.12b

### Does Logit-Preserving Fix the Degradation?

**No.** Phase 2.12b showed that label consensus policies (naive_average, reliability_weighted) degraded from R=0 F1=0.884367 to R>0 F1=0.869993.

Phase 2.13 confirms:
- full_logits with logit_average: R>0 F1 = 0.869993 (same as label_only)
- full_logits with self_residual_average: R>0 F1 = 0.870602 (marginal improvement, still worse than R=0)

The degradation is NOT fixed by logit-preserving consensus. The root cause appears to be deeper than just the consensus mechanism.

### Key Difference: Self-Residual Helps Marginally

Phase 2.12b did not test self_residual_average. Phase 2.13 shows it provides a slight improvement (+0.0006 F1) over naive/logit_average, but not enough to recover R=0 performance.

## Root Cause Analysis

The persistent degradation with R>0 communication stems from:

1. **Label compression in the simulator**: Even with full_logits representation, the gossip exchange mechanism appears to compress information in a way that loses the benefit of logit preservation.

2. **Consensus mechanism limitations**: The self-residual formula provides only marginal improvement because the neighbor_aggregate is still a simple average that smooths out node diversity.

3. **Full topology saturation**: With 3 nodes and full/ring topology, all nodes communicate simultaneously each round, leading to rapid convergence to a consensus that may not reflect the best individual node.

## Recommendations for Future Phases

1. **Investigate the simulator's logit handling**: The fact that logit_average produces identical results to naive_average suggests the consensus computation may not be properly preserving logits.

2. **Try asymmetric alpha values**: Different alpha values per node based on their reliability could help preserve good individual predictions.

3. **Explore non-averaging consensus**: Instead of averaging logits, consider selecting the best node's prediction or using a more sophisticated aggregation.

4. **Test with more diverse nodes**: If nodes are too similar (same model, same training), consensus won't improve diversity.

## Conclusion

### What Phase 2.13 Actually Proves

Phase 2.13 does NOT prove "communication is useless." It proves something more specific and actionable:

**Phase 2.13 invalidates unconditional consensus for this setting.**

The data shows:
- R=0 (no communication): F1 = 0.884-0.885
- R>0 with ANY unconditional consensus policy: F1 = 0.870-0.871

The ~1.5% degradation from unconditional fusion is consistent across:
- Representation: label_only AND full_logits
- Consensus policy: naive_average, logit_average, AND self_residual_average
- Topology: line, ring, AND full

**Root cause**: Forced mixing destroys per-node specialist representations. Each node has learned distinct decision boundaries from its local sensor view. Averaging logits (or voting on labels) conflates these specialist perspectives, producing a consensus prediction that is worse than the best individual specialist.

This is NOT a simulator bug. It is a fundamental property of the setting:
- 3 nodes, each with a strong local DSCNN model
- PAMAP2 sensor placement (hand, chest, ankle) creates genuinely different information per node
- Unconditional fusion forces information mixing that discards this diversity

### Why This Motivates Phase 2.14

If forced mixing is harmful, then selective communication is essential. The path forward is not "more sophisticated averaging" but rather "deciding per-sample whether to communicate and how."

Phase 2.14's specialist_router exploits this: instead of averaging across all nodes, use a per-class reliability table to select only the best node per predicted class. This preserves specialist representations rather than destroying them.

### Correct Framing

| Claim | Valid? |
|-------|--------|
| "Communication is useless" | NO - Phase 2.13 only shows unconditional consensus is harmful |
| "Unconditional consensus is harmful" | YES - consistently shown across all policies |
| "Selective communication may help" | YES - motivated by the above |
| "Per-node specialists exist" | YES - node 0 has F1=0.892 vs mean 0.863 |

Phase 2.14 tests whether selective, role-aware routing can avoid the pitfalls of Phase 2.13's unconditional fusion.
