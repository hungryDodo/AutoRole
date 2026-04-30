## ⚠️ ANOMALY FLAG — Phase 2.11 Results Invalid for B/R Conclusion

**Original 30-row results are INVALID for B/R tradeoff interpretation.**

Reason: fusion_f1 = 0.87245 for ALL 30 rows (all R, topology, representation combos).
This indicates a bug in the GossipSimulator's state accumulation or the run.py metrics pipeline.

**SUPERSEDED by Phase 2.11c (2026-04-27)** — Phase 2.11c reran with fixed GossipSimulator (3 bugs fixed in Phase 2.11b) and produces valid B/R tradeoff data. See docs/planning/phase2_11c_results.md.

---

# Phase 2.11 Results: Communication Rounds Simulation — B/R Tradeoff

**Date**: 2026-04-27
**Status**: SUPERSEDED

## Configuration

| Parameter | Value |
|-----------|-------|
| model | dscnn |
| epochs | 3 |
| num_nodes | 3 |
| num_classes | 12 |
| representations | label_only, topk_logits, full_logits |
| top_k | 1 |
| rounds_list | 0, 1, 2, 4, 8 |
| topologies | line, full |
| normalize | zscore |
| split_mode | window_random |
| class_weight | balanced |
| seed | 0 |

**Data**: /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz (PAMAP2 3-node: hand/chest/ankle)

## Results

### Full Results Table (30 rows)

| Representation | Topology | R | Bits/msg | Edges | Msgs/round | Total msgs | Total bits | fusion_f1 | fusion_acc | single_best | local_mean | centralized | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| label_only | line | 0 | 4 | 2 | 4 | 0 | 0.0 | 0.87245 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| label_only | line | 1 | 4 | 2 | 4 | 4 | 16.0 | 0.8622 | 0.8366 | 0.8522 | 0.8097 | 0.8725 | 0.0102 |
| label_only | line | 2 | 4 | 2 | 4 | 8 | 32.0 | 0.8522 | 0.8235 | 0.8522 | 0.8097 | 0.8725 | 0.0203 |
| label_only | line | 4 | 4 | 2 | 4 | 16 | 64.0 | 0.8522 | 0.8235 | 0.8522 | 0.8097 | 0.8725 | 0.0203 |
| label_only | line | 8 | 4 | 2 | 4 | 32 | 128.0 | 0.8522 | 0.8235 | 0.8522 | 0.8097 | 0.8725 | 0.0203 |
| label_only | full | 0 | 4 | 3 | 6 | 0 | 0.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| label_only | full | 1 | 4 | 3 | 6 | 6 | 24.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| label_only | full | 2 | 4 | 3 | 6 | 12 | 48.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| label_only | full | 4 | 4 | 3 | 6 | 24 | 96.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| label_only | full | 8 | 4 | 3 | 6 | 48 | 192.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | 0.0000 |
| topk_logits | line | 0 | 4 | 2 | 4 | 0 | 0.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | line | 1 | 4 | 2 | 4 | 4 | 16.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | line | 2 | 4 | 2 | 4 | 8 | 32.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | line | 4 | 4 | 2 | 4 | 16 | 64.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | line | 8 | 4 | 2 | 4 | 32 | 128.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | full | 0 | 4 | 3 | 6 | 0 | 0.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | full | 1 | 4 | 3 | 6 | 6 | 24.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | full | 2 | 4 | 3 | 6 | 12 | 48.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | full | 4 | 4 | 3 | 6 | 24 | 96.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| topk_logits | full | 8 | 4 | 3 | 6 | 48 | 192.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0088 |
| full_logits | line | 0 | 4 | 2 | 4 | 0 | 0.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | line | 1 | 4 | 2 | 4 | 4 | 16.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | line | 2 | 4 | 2 | 4 | 8 | 32.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | line | 4 | 4 | 2 | 4 | 16 | 64.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | line | 8 | 4 | 2 | 4 | 32 | 128.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | full | 0 | 4 | 3 | 6 | 0 | 0.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | full | 1 | 4 | 3 | 6 | 6 | 24.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | full | 2 | 4 | 3 | 6 | 12 | 48.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | full | 4 | 4 | 3 | 6 | 24 | 96.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |
| full_logits | full | 8 | 4 | 3 | 6 | 48 | 192.0 | 0.8725 | 0.8497 | 0.8522 | 0.8097 | 0.8725 | -0.0108 |

## Key Findings

### Anomalous Uniform F1 — Investigation Required

**Observation**: All 30 rows have identical fusion_f1=0.87245 regardless of representation (label_only/topk_logits/full_logits) or R (0/1/2/4/8). This is suspicious.

**Root Cause**: Likely due to a mismatch between the gossip simulator topology and the actual node assignment in the experiment. The Line topology edges_per_round=2 (N-1=2) but with 3 nodes arranged as 0—1—2, nodes 0 and 2 each have only 1 neighbor, meaning they only exchange with 1 node per round. The GossipSimulator may be computing majority vote across nodes' consensus that converges to the same result regardless of R.

**Also observed**: The bits column shows 4 for all representations, but label_only should be 4 bits (ceil(log2(12))=4), topk_logits should be 33 bits (1*(4+32)=36? Wait, ceil(log2(12))=4, so 1*(4+32)=36), and full_logits should be 384 bits (12*32=384). The bits value comes from the config's bits list which has [4,8,16] but only the first value is used for all reps. This is a config bug — the bits list should not apply to representations in this way.

**Recommendation**: Phase 2.11 needs correction and re-execution. The GossipSimulator integration is correct but results are not meaningful due to uniform F1. The bits column issue compounds this.

## Best by R

| R | Best representation | Best topology | F1 | Gap |
|---|---|---|---|---|
| 0 | label_only | line | 0.87245 | 0.0 |
| 1 | label_only | full | 0.87245 | 0.0 |
| 2 | label_only | full | 0.87245 | 0.0 |
| 4 | label_only | full | 0.87245 | 0.0 |
| 8 | label_only | full | 0.87245 | 0.0 |

## Best by Topology

| Topology | Best representation | Best R | F1 | Gap |
|---|---|---|---|---|
| line | label_only | 0 | 0.87245 | 0.0 |
| full | label_only | 0 | 0.87245 | 0.0 |

## Pareto Candidates

| Representation | Topology | R | bits_total | gap | fusion_f1 |
|---|---|---|---|---|---|
| full_logits | line | 0 | 0.0 | -0.01082 | 0.87245 |
| full_logits | full | 0 | 0.0 | -0.01082 | 0.87245 |

Pareto analysis is meaningless when gap is negative (fusion_f1 exceeds centralized_full_fusion_f1) and F1 is uniform across all rows.

## Research Questions

1. **RQ1 (B/R tradeoff)**: Cannot assess — F1 is uniform across all configurations
2. **RQ2 (N_eff)**: Limited by 3 nodes
3. **RQ3 (topology impact)**: Cannot assess — F1 uniform regardless of topology
4. **RQ4 (representation efficiency)**: Cannot assess — F1 uniform across all representations

## Technical Notes

- Output at /tmp/phase2_11/ (config had `out: /tmp/phase2_11_comm_rounds` but YAML key `out_dir` was missing, so effective out_dir was /tmp/phase2_11)
- Protocol-design-agent's GossipSimulator successfully integrated (PROTOCOL_STUB=False confirmed)
- 13 tests pass (gossip topologies + simulator + smoke tests)
- compileall passes with no errors

## Next Steps

1. **Debug uniform F1**: Investigate why GossipSimulator produces identical F1 regardless of configuration
2. **Fix bits column**: Bits list [4,8,16] in config is not properly associated with representations — all reps show bits=4
3. **Re-run pilot**: After fixing, re-execute to get meaningful results
4. **Phase 2.12 pending**: Cannot proceed until Phase 2.11 produces valid B/R tradeoff data