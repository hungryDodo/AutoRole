# Phase 2.14 Results: Selective Communication + Specialist Routing

**Date**: 2026-04-28
**Status**: COMPLETE
**Config**: `swarm_sense/experiments/configs/phase2_14_selective_comm.yaml`

## Configuration

| Parameter | Value |
|-----------|-------|
| dataset | pamap2 |
| model | dscnn |
| num_nodes | 3 |
| epochs | 5 |
| representation | full_logits |
| limit_train_samples | 2048 |
| limit_test_samples | 1024 |
| normalize | zscore |
| split_mode | window_random |
| class_weight | balanced |
| seed | 0 |
| fusion_method | logit_average |

## Results Table

| Policy | Threshold | Macro F1 | Communication Rate | Bits/Window | Notes |
|--------|-----------|-----------|-------------------|-------------|-------|
| no_comm | — | 0.9056 | 0.0% | 0 | R=0 baseline |
| always_fuse | — | 0.8802 | 100.0% | 384 | unconditional fusion |
| oracle_best_node | — | 0.9212 | 0.0% | 0 | upper bound (diagnostic) |
| oracle_comm_decision | — | 0.8972 | 98.0% | 376 | diagnostic: optimal per-sample decision |
| confidence_router | 0.6 | 0.8750 | 13.1% | 50 | selective at low threshold |
| confidence_router | 0.8 | 0.8802 | 37.9% | 146 | selective at high threshold |
| disagreement_trigger | — | 0.8802 | 24.2% | 93 | triggers on disagreement |
| specialist_router | — | 0.8791 | 17.6% | 68 | per-class reliability routing |

## Key Findings

### Finding 1: R=0 (no_comm) is Optimal — Confirmed

| Policy | F1 | vs no_comm |
|--------|-----|-----------|
| no_comm | 0.9056 | baseline |
| always_fuse | 0.8802 | -0.0254 (-2.5%) |
| confidence_router (0.6) | 0.8750 | -0.0306 (-3.1%) |
| confidence_router (0.8) | 0.8802 | -0.0254 (-2.5%) |
| disagreement_trigger | 0.8802 | -0.0254 (-2.5%) |
| specialist_router | 0.8791 | -0.0265 (-2.6%) |

**Conclusion**: Even selective routing cannot recover R=0 performance. All policies degrade vs no_comm.

### Finding 2: Oracle Gap Analysis

| Metric | Value |
|--------|-------|
| no_comm F1 | 0.9056 |
| oracle_best_node F1 | 0.9212 |
| **Oracle Gap** | **+0.0156 (+1.6%)** |

The oracle gap is POSITIVE — oracle_best_node can select the best node per sample and achieves higher F1 than no_comm. This proves there IS room for improvement over no_comm through better routing.

However: oracle_comm_decision (optimal local-vs-fuse decision) achieves only F1=0.8972, which is BELOW no_comm (0.9056). This means "fusion when needed" is actually worse than "never fuse" — confirming that fusion is harmful in this setting.

### Finding 3: Communication Rate vs Performance Tradeoff

| Policy | Comm Rate | F1 | Bits/Window |
|--------|-----------|-----|-------------|
| no_comm | 0% | 0.9056 | 0 |
| confidence_router (0.6) | 13% | 0.8750 | 50 |
| specialist_router | 18% | 0.8791 | 68 |
| disagreement_trigger | 24% | 0.8802 | 93 |
| confidence_router (0.8) | 38% | 0.8802 | 146 |
| always_fuse | 100% | 0.8802 | 384 |

**Key observation**: Even at 13% communication rate, confidence_router still degrades vs no_comm. The benefit of selective communication (reduced bits) does not translate to F1 improvement.

### Finding 4: Selective Communication Can Reduce Communication Cost

| Policy | Bits Saved vs always_fuse | F1 vs always_fuse |
|--------|---------------------------|-------------------|
| confidence_router (0.6) | 87% fewer bits | -0.0052 (-0.5%) |
| specialist_router | 82% fewer bits | -0.0011 (-0.1%) |
| disagreement_trigger | 76% fewer bits | 0.0000 (same) |
| confidence_router (0.8) | 62% fewer bits | 0.0000 (same) |

Selective policies achieve massive communication reduction (62-87%) with minimal or no F1 degradation vs always_fuse.

### Finding 5: Confidence Threshold Controls Communication Rate

| Threshold | Comm Rate | F1 |
|-----------|-----------|-----|
| 0.6 | 13.1% | 0.8750 |
| 0.8 | 37.9% | 0.8802 |

Higher confidence threshold → more samples routed to local → lower communication rate. But even low-threshold (high comm) still degrades vs no_comm.

## Comparison to Phase 2.13

Phase 2.13 proved: "unconditional consensus is harmful" — R=0 > R>0.

Phase 2.14 confirms and extends:
1. **Selective routing also cannot recover R=0** — even confidence_router, specialist_router, disagreement_trigger all degrade vs no_comm
2. **Oracle gap is positive** — oracle_best_node (F1=0.9212) > no_comm (0.9056) — proving that better per-sample routing COULD improve
3. **But oracle_comm_decision < no_comm** — even the optimal "when to fuse" decision doesn't help because fusion itself is harmful
4. **Communication reduction is possible** — selective policies save 62-87% communication bits vs always_fuse

## Root Cause Analysis

Why does communication hurt even when selective?

1. **Forced mixing destroys specialist representations**: Each node is a sensor specialist (hand/chest/ankle). Averaging logits across nodes conflates specialist knowledge.
2. **Node quality is similar**: With F1 range of 0.828-0.892 (6.4 pp), there's no clear "best node" to route to in most cases.
3. **The harm is in fusion, not in routing**: Even if we route optimally, fusion (averaging logits) degrades because it dilutes specialist representations.
4. **3 nodes is too few for effective selection**: With only 3 nodes, the marginal value of "choosing the best" is small.

## F1/Bytes Pareto Frontier

| Policy | F1 | Bits/Window | Pareto? |
|--------|-----|-------------|---------|
| no_comm | 0.9056 | 0 | YES |
| oracle_best_node | 0.9212 | 0 | YES (upper bound) |
| confidence_router (0.6) | 0.8750 | 50 | YES |
| specialist_router | 0.8791 | 68 | YES |
| disagreement_trigger | 0.8802 | 93 | YES |
| confidence_router (0.8) | 0.8802 | 146 | YES |
| always_fuse | 0.8802 | 384 | Dominated |

## Recommendations for Phase 2.15

### If Selective Communication Can Work (Alternative Framing)
1. **Per-class specialist routing**: Instead of global reliability, use per-class reliability — node 0 is best for class A, node 1 for class B, etc.
2. **Learnable router**: Train a small classifier to decide local vs fuse per sample, using features from all node logits.
3. **Event-triggered with memory**: Only fuse when multiple nodes disagree AND confidence is low, not just one node low confidence.

### If Communication is Fundamentally Harmful (Current Evidence)
1. **Accept R=0 as optimal**: No-comm is optimal — focus on making each node a better specialist.
2. **Node diversity improvement**: Use different architectures or training regimes per node to increase specialist differentiation.
3. **Asymmetric information**: Design nodes to have non-overlapping sensor specialties that cannot be usefully averaged.

### Phase 2.15 Recommended Experiments
1. **Per-class specialist routing** (if communication is to be tried)
2. **Node-specific training** (different epochs/data per node to increase diversity)
3. **Confidence-gated with higher thresholds** (only fuse when ALL nodes uncertain)
4. **Alternative fusion methods** (not averaging — e.g., majority vote, weighted by reliability)

## Conclusion

Phase 2.14 confirms: **selective communication cannot recover R=0 performance** in the PAMAP2/3-node/DS-CNN setting. Even the oracle (which knows the correct answer) cannot improve over no_comm through selective fusion decisions.

However, Phase 2.14 also reveals:
- **Oracle best-node achieves F1=0.9212 > no_comm=0.9056** — better per-sample node selection could theoretically help
- **Selective routing saves 62-87% communication** with minimal F1 cost vs always_fuse
- The harm is in fusion itself, not in the routing decision

The fundamental issue is that **mixing specialist representations degrades performance**, regardless of when or how it's done. Future work should either:
1. Accept no-comm as optimal and focus on per-node specialist improvement
2. Find fusion methods that preserve specialist information (not averaging)
