# Phase 2.12b Results: Consensus Policy Sensitivity

**Date**: 2026-04-28
**Status**: COMPLETE
**Config**: `swarm_sense/experiments/configs/phase2_12b_policy_sensitivity.yaml`

## Configuration

| Parameter | Value |
|-----------|-------|
| dataset | pamap2 |
| node_view | pamap2_3node |
| model | dscnn |
| num_nodes | 3 |
| epochs | 5 |
| representation | full_logits |
| bits | 8 |
| top_k | 1 |
| rounds | 0, 1, 2, 4 |
| topology | full |
| consensus_policies | naive_average, reliability_weighted |
| limit_train_samples | 2048 |
| limit_test_samples | 1024 |
| seed | 0 |

## Results (8 rows)

### Full Results Table

| R | Consensus Policy | Fusion F1 | Single Best | Centralized | Gap | Messages |
|---|-------------------|------------|-------------|-------------|-----|----------|
| 0 | naive_average | 0.884367 | 0.869993 | 0.884367 | 0.000 | 0 |
| 0 | reliability_weighted | 0.884367 | 0.869993 | 0.884367 | 0.000 | 0 |
| 1 | naive_average | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 6 |
| 1 | reliability_weighted | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 6 |
| 2 | naive_average | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 12 |
| 2 | reliability_weighted | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 12 |
| 4 | naive_average | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 24 |
| 4 | reliability_weighted | 0.869993 | 0.869993 | 0.884367 | -0.014374 | 24 |

### Node Validation F1s (for reliability weighting)
Computed from validation set: `[0.8916, 0.8705, 0.8280]`

## Key Findings

### Finding 1: Policy Independence
- **Both naive_average and reliability_weighted produce IDENTICAL results** across all rounds
- The "full" topology causes all nodes to communicate simultaneously in each round, resulting in a majority label consensus that doesn't benefit from reliability weighting

### Finding 2: R=0 is Optimal
- R=0 (no communication) achieves the highest fusion F1 of 0.884367
- R>0 causes degradation to 0.869993 (single best node level)
- This contradicts the goal: communication should improve or at least maintain R=0 performance

### Finding 3: Communication Causes Convergence to Worse Prediction
- After R=1+ gossip rounds, fusion_f1 equals single_best_node_f1 (0.869993)
- This indicates the consensus mechanism converges to a single node's prediction rather than combining diverse information
- The best individual node (node 0, F1=0.892) does better than the consensus result

### Finding 4: No Recovery of R=0 Performance
- **No policy recovers R=0 performance** - both policies degrade with communication
- Reliability weighting (which uses node validation F1s) provides no benefit over naive averaging

## Root Cause Analysis

The degradation with multi-round communication stems from:

1. **Label consensus artifact**: The simulator uses majority label voting across accumulated labels
2. **Information loss**: Each round's majority voting compresses diverse logits into a single label, losing confidence information
3. **Convergence to local mode**: With 3 nodes and majority voting, the most common label wins - but this doesn't represent the weighted aggregate of model predictions

## Comparison to Phase 2.12

Phase 2.12 (role-aware) showed similar pattern: confidence/reliability weighting didn't help vs naive_average. The key difference is the additional policies (hard_top1, oracle_best, self_residual) were not available in the simulator.

## Recommendations for Phase 2.13

1. **Implement self-residual consensus**: This may help by not conflating all nodes' predictions
2. **Logit-based consensus (not label)**: Switch from majority label voting to averaging logits before argmax
3. **Reduce communication frequency**: Instead of full topology each round, sparse communication may preserve diversity
4. **Node diversity improvement**: Consider asymmetric training (different epochs/data) to increase model diversity

## Conclusion

The naive_average and reliability_weighted policies are **functionally equivalent** under the full topology condition. Neither policy recovers R=0 performance, indicating fundamental issues with the multi-round label consensus approach.

**Key framing correction**:当前的 label-consensus / label-voting gossip 机制不适合 DSCNN/PAMAP2。PAMAP2 仍然是主数据集，DS-CNN 仍然是强 local model。通信导致性能下降的原因在于 consensus 机制本身（majority label voting），而非模型或数据集的选择问题。

Phase 2.13 should explore different consensus mechanisms (self-residual, logit averaging) to address these limitations.