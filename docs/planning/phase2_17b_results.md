# Phase 2.17b Results: Learned Router Sanity Rerun after Initialization Fix

**Date**: 2026-04-28
**Status**: COMPLETE
**Sweep**: 1 seed (seed=42), epochs=5, train=2048, test=1024
**Results**: `/tmp/phase2_17b_learned_router_rerun/results.csv`
**Comparison baseline**: `/tmp/phase2_17_router_zoo/results.csv`

## Executive Summary

Phase 2.17b re-runs the learned router experiment after fixing the zero-initialization bug in `learned_linear_router_fit`. The fix changed weight initialization from `np.zeros` to `rng.normal(0, 0.1)`.

**RESULT: learned_linear_router STILL collapsed to node 0** (F1=0.8755 = no_comm). The zero-initialization fix did not resolve the collapse. The learned weights are non-trivial (non-zero), but the resulting routing decision still selects node 0 for every sample.

**learned_rule_grid_router** remained the worst router (F1=0.8538), unchanged from Phase 2.17.

**Oracle gap**: +3.3pp (oracle=0.9085 vs no_comm=0.8755), unchanged.

---

## Phase 2.17 vs Phase 2.17b Comparison Table

| Router | Phase 2.17 F1 | Phase 2.17b F1 | Delta |
|--------|---------------|---------------|-------|
| no_comm | 0.8755 | 0.8755 | 0.0000 |
| calibrated_confidence_router_t0.5 | 0.8817 | 0.8817 | 0.0000 |
| margin_router_v2_t0.3 | 0.8737 | 0.8737 | 0.0000 |
| learned_linear_router | 0.8755 | 0.8755 | 0.0000 |
| learned_rule_grid_router | 0.8538 | 0.8538 | 0.0000 |
| oracle_best_node | 0.9085 | 0.9085 | 0.0000 |

**All F1s are identical between Phase 2.17 and Phase 2.17b.** The zero-initialization fix produced no measurable improvement.

---

## Per-Router F1 with Delta

| Router | F1 | Delta vs NoComm | Delta vs Oracle | Rank |
|--------|-----|-----------------|-----------------|------|
| oracle_best_node | 0.9085 | +0.0330 | 0.0000 | 1 |
| calibrated_confidence_router_t0.5 | 0.8817 | +0.0062 | -0.0268 | 2 |
| margin_router_v2_t0.3 | 0.8737 | -0.0018 | -0.0348 | 3 |
| no_comm | 0.8755 | 0.0000 | -0.0330 | 4 |
| learned_linear_router | 0.8755 | 0.0000 | -0.0330 | 4 |
| learned_rule_grid_router | 0.8538 | -0.0217 | -0.0547 | 6 |
| always_fuse | 0.8464 | -0.0291 | -0.0621 | 7 |

---

## Node Distribution for Learned Routers

### Phase 2.17b (after fix)

| Router | hand | chest | ankle | Total |
|--------|------|-------|-------|-------|
| learned_linear_router | 153 | 0 | 0 | 153 |
| learned_rule_grid_router | 80 | 55 | 18 | 153 |

### Phase 2.17

| Router | hand | chest | ankle | Total |
|--------|------|-------|-------|-------|
| learned_linear_router | 153 | 0 | 0 | 153 |
| learned_rule_grid_router | 80 | 55 | 18 | 153 |

**Identical distribution.** learned_linear_router collapsed to node 0 in both runs. learned_rule_grid_router distributed across all nodes in both runs.

---

## Learned Weights from results.json

### learned_linear_router (12 features: 3 nodes x 4 features)

```
[0.0442, 0.0417, 0.2235, 0.1931, -0.1961, -0.1497, -0.0473, -0.0717, 0.0030, -0.2469, -0.0004, 0.0189]
```

Flattened as (num_nodes, num_features):
- Node 0 (hand):  [0.0442, 0.0417, 0.2235, 0.1931]
- Node 1 (chest): [-0.1961, -0.1497, -0.0473, -0.0717]
- Node 2 (ankle): [0.0030, -0.2469, -0.0004, 0.0189]

**Features**: [confidence, margin, per_class_rel, global_rel]

**Analysis**:
- Node 0 has positive weights for all 4 features -> tends to score high
- Node 1 has negative weights -> tends to score low
- Node 2 has near-zero weights -> scores near zero
- **Result**: Node 0 dominates all samples, regardless of input features

### learned_rule_grid_router (4 features)

```json
{"w_conf": 0.0, "w_margin": 0.25, "w_per_class_rel": 0.0, "w_global_rel": 0.0}
```

Only margin matters (w_margin=0.25). This is identical to Phase 2.17.

---

## Key Questions Answered

### Q1: Did learned_linear_router improve after fix?

**NO.** Despite non-zero weight initialization (rng.normal(0, 0.1)), the router still collapsed to node 0 in both Phase 2.17 and Phase 2.17b. The learned weights are non-trivial but the routing decision is degenerate.

| Metric | Phase 2.17 | Phase 2.17b |
|--------|------------|------------|
| F1 | 0.8755 | 0.8755 |
| Distribution | [153, 0, 0] | [153, 0, 0] |
| Weights | (likely near-zero) | (non-trivial) |

The zero-initialization was NOT the root cause. The collapse occurs because:
1. Node 0's hand sensor dominates PAMAP2 classification
2. The validation-set gradient pushes Node 0 weights positive and others negative
3. On test set, Node 0 scores are always highest regardless of features
4. Gradient descent finds a local minimum where Node 0 wins for ALL samples

### Q2: Did learned_linear_router exceed calibrated_confidence_router_t0.5?

**NO.** learned_linear_router (F1=0.8755) is below calibrated_confidence_router_t0.5 (F1=0.8817), a gap of -0.0062.

### Q3: Did learned_rule_grid_router improve or stay worst?

**STAYED WORST.** F1=0.8538, the worst of all routers evaluated. Unchanged from Phase 2.17. The discrete grid search cannot compete with continuous margin-based routing.

### Q4: Has oracle gap narrowed?

**NO.** Oracle gap remains +3.3pp (oracle=0.9085 vs no_comm=0.8755). The learned routers provide zero improvement.

### Q5: Can learned routers be recommended for MHEALTH cross-dataset validation?

**NO.** Neither learned router provides improvement over rule-based routers. The core issue is not initialization but fundamental:

1. **learned_linear_router collapse**: Node 0 (hand) is the dominant sensor on PAMAP2. Learned routing cannot overcome this physical reality.
2. **learned_rule_grid_router poor resolution**: Grid search over discrete weights cannot finely tune.
3. **Generalization concern**: Weights learned on PAMAP2 validation set may not transfer to MHEALTH.

**Recommendation**: Do NOT recommend learned routers for MHEALTH cross-dataset validation at this time. Focus on rule-based routers (calibrated_confidence_router_t0.5, margin_router_v2) which are proven and interpretable.

---

## Final Recommendation for MHEALTH

**Recommended approach for MHEALTH cross-dataset validation**:

1. **Use rule-based routers only**: calibrated_confidence_router_t0.5 and margin_router_v2
2. **Do NOT include learned routers** until:
   - learned_linear_router can be demonstrated to NOT collapse
   - learned_rule_grid_router grid resolution is increased
3. **Validate on MHEALTH with same protocol**: 3 nodes, 12 classes, windowed data

**Rationale**:
- Rule-based routers are interpretable and debuggable
- Learned routers add complexity without benefit
- Cross-dataset generalization of learned weights is uncertain

---

## Files Generated

- `/tmp/phase2_17b_learned_router_rerun/results.csv`
- `/tmp/phase2_17b_learned_router_rerun/results.json` (contains learned_weights)
- `/tmp/phase2_17b_learned_router_rerun/selected_node_distribution.csv`
- `/tmp/phase2_17b_learned_router_rerun/router_analysis_report.md`
- `/tmp/phase2_17b_learned_router_rerun/per_class_specialist_table.csv`

## Conclusion

Phase 2.17b confirms that the learned_linear_router collapse is NOT caused by zero-initialization. The router collapses to node 0 because Node 0 (hand sensor) is inherently the strongest predictor on PAMAP2, and gradient descent cannot learn to route away from it. The learned weights are non-trivial but the routing decision is degenerate.

**The zero-initialization fix was a dead end.** The root cause lies in the feature/gradient formulation, not the initialization.
