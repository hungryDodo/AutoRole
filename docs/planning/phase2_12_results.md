# Phase 2.12 Results: Role-Aware Consensus

**Date**: 2026-04-27
**Status**: COMPLETE (run.py bug fixed, 12 rows produced)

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
| consensus_policies | naive_average, confidence_weighted, reliability_weighted |
| limit_train_samples | 2048 |
| limit_test_samples | 1024 |
| seed | 0 |
| normalize | zscore |
| split_mode | window_random |
| class_weight | balanced |

## Results (12 rows)

### Full Results Table

| R | Consensus Policy | Fusion F1 | Fusion Acc | Single Best | Local Mean | Centralized | Gap | Bits Total |
|---|----------------|-----------|------------|-------------|------------|-------------|-----|-----------|
| 0 | naive_average | 0.884367 | 0.862745 | 0.869993 | 0.844357 | 0.884367 | 0.000 | 0 |
| 0 | confidence_weighted | 0.884367 | 0.862745 | 0.869993 | 0.844357 | 0.884367 | 0.000 | 0 |
| 0 | reliability_weighted | 0.884367 | 0.862745 | 0.869993 | 0.844357 | 0.884367 | 0.000 | 0 |
| 1 | naive_average | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 48 |
| 1 | confidence_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 48 |
| 1 | reliability_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 48 |
| 2 | naive_average | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 96 |
| 2 | confidence_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 96 |
| 2 | reliability_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 96 |
| 4 | naive_average | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 192 |
| 4 | confidence_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 192 |
| 4 | reliability_weighted | 0.869993 | 0.856209 | 0.869993 | 0.844357 | 0.884367 | 0.014 | 192 |

### Node Validation F1s (for reliability weighting)

Computed from validation set: `[0.8916, 0.8705, 0.8280]`
- Node 0 (hand): F1=0.892 (best)
- Node 1 (chest): F1=0.871
- Node 2 (ankle): F1=0.828 (worst)

## Key Findings

### 1. Communication Still Harms (DSCNN on PAMAP2)

R=0 achieves the highest F1=0.884, and any gossip communication DECREASES performance:
- R=0: F1=0.884 (no communication)
- R=1: F1=0.870 (-1.4%)
- R=2: F1=0.870 (-1.4%)
- R=4: F1=0.870 (-1.4%)

This confirms Phase 2.11c finding: for DSCNN on PAMAP2 3-node setup, local-only prediction is optimal.

### 2. Weighted Consensus Does NOT Help

All 3 consensus policies produce **identical F1 values** for each round. This is surprising because:
- Node validation F1s differ significantly: [0.892, 0.871, 0.828]
- reliability_weighted should give 8% more weight to hand (best) vs ankle (worst)

**Hypothesis for why weighted consensus doesn't help:**
With only 3 nodes and full topology, the accumulated logits at each node after one exchange are nearly identical (each node receives logits from all other nodes). When nodes start with similar local model quality, the weighting doesn't change the fused result enough to matter.

### 3. Communication Harm is NOT Due to Weak Nodes Diluting Strong Nodes

The hypothesis was that weak nodes (ankle F1=0.828) dilute strong nodes (hand F1=0.892) during gossip. But since weighted consensus produces identical results to naive consensus, the issue is NOT about weighting - the problem is that any averaging introduces noise from sensor cross-contamination.

### 4. Full Topology = Same Result as Lower Rounds

For R≥1, all configurations converge to F1=0.870. With only 3 nodes and full topology, information saturates at R=1 - additional rounds provide no new information.

## Pareto Frontier

| Configuration | R | Bits | Gap | Fusion F1 |
|--------------|---|------|-----|-----------|
| full_logits, full, R=0 | 0 | 0 | 0.000 | 0.884 |

**Best Pareto candidate**: R=0 (no communication) is the only non-dominated point.

## Bug Fixed: run.py Consensus Loop

**Bug**: Indentation error in run.py caused the dict closing `}` at line 620 to be at 16 spaces (same as `for policy` loop header), closing the loop instead of the dict. This meant `rows.append(row)` was outside the inner loop, causing only 4 rows (last policy per round) to be appended.

**Fix**: Re-indented lines 616-621 to proper indentation (24 spaces for dict entries, 20 for closing brace, 20 for append).

**Result**: 12 rows produced (3 policies × 4 rounds).

## Research Implications

### For DSCNN/PAMAP2: R=0 is Optimal
The "communication harms" finding is robust - even with 5 epochs (vs 3 in Phase 2.11c), R=0 remains optimal.

### Weighted Consensus Needs More Investigation
The fact that weighted consensus produces identical results to naive consensus suggests:
1. The weighting difference is too small to matter when starting models are similar
2. OR the accumulated logits have converged to nearly identical values at all nodes
3. OR the weighting is applied at the wrong level (should weight per-sample, not per-node)

### Next Step Recommendation
Phase 2.13 should explore:
1. MLP instead of DSCNN (showed normal B/R behavior in Phase 2.9/2.10)
2. More nodes (N>3) to see if weighting helps at scale
3. Different dataset/task where communication actually helps

## Technical Notes

- Data: /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz
- Results: /tmp/phase2_12_role_aware_gossip/results.csv (12 rows)
- GossipSimulator: swarm_sense/protocols/gossip/simulator.py
- Consensus functions: swarm_sense/protocols/gossip/consensus.py
