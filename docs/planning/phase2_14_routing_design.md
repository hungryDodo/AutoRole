# Phase 2.14 Design: Selective Routing Policies

**Date**: 2026-04-28
**Status**: DESIGN
**Parent Finding**: Phase 2.13 conclusion boundary — unconditional consensus is harmful; communication must be selective and role-aware

## Motivation

Phase 2.13 demonstrated that unconditional consensus (always fusing across all nodes) degrades F1 by ~1.5% compared to no communication. The root cause is that forced mixing destroys per-node specialist representations. Each node has learned distinct decision boundaries from its local sensor view, and averaging logits or voting on labels conflates these specialist perspectives.

Phase 2.14 explores a fundamentally different architecture: **selective routing**. Instead of asking "how should we fuse?" we ask "should we communicate at all, and if so, whose prediction should we use?"

## Architecture

At inference time, each node has access to:
- `local_logits`: (N, num_classes) — this node's raw model output
- `peer_logits`: dict of {node_id: (N, num_classes)} — received from neighbors

The router examines these logits and decides: **which node's prediction to use, or whether to fuse**.

## Policy Definitions

All policies share the same interface:
- **Input**: `all_logits` dict {node_id: (N, num_classes)}, shape (N, num_classes) per node
- **Output**: `final_predictions` (N,) — class indices
- **Communication cost**: bits transmitted (varies by policy and whether communication occurs)

---

### Policy 1: `no_comm` (R=0 Baseline)

**Description**: Each node uses only its local prediction. No communication occurs.

**Decision rule**: Always use local node's argmax (node 0 as representative).

**Input**: `{0: local_logits}` only
**Decision**: `argmax(local_logits, axis=1)`
**Output**: Class index per sample

**Communication cost**: 0 bits

**Expected behavior**: Baseline F1 from Phase 2.13: ~0.884-0.885 for PAMAP2/dscnn.

---

### Policy 2: `always_fuse` (Unconditional Fusion Baseline)

**Description**: Average logits across all nodes, then argmax. This is the unconditional gossip baseline from Phase 2.13.

**Decision rule**: Always fuse (no routing decision).

**Input**: All nodes' logits `{0: logits_0, 1: logits_1, 2: logits_2}`
**Decision**: `argmax(mean(all_logits), axis=1)`
**Output**: Fused class index per sample

**Communication cost**: `num_nodes * bits_per_message` per sample (send all logits to fusion point)

**Expected behavior**: F1 ~0.870-0.871 from Phase 2.13. Used as comparison baseline.

---

### Policy 3: `confidence_router`

**Description**: If the most confident node's confidence exceeds a threshold, use that node's prediction. Otherwise, fuse.

**Confidence definition**: `max(softmax(logits))` per sample, then mean across samples.

**Decision rule**:
```
best_node = argmax_node(max_confidence_per_sample)  # node with highest mean confidence
if mean_confidence[best_node] >= threshold:
    return argmax(node_logits[best_node])
else:
    return argmax(mean(all_node_logits))
```

**Thresholds to test**: 0.5, 0.6, 0.7, 0.8, 0.9

**Input**: All nodes' logits `{node_id: (N, num_classes)}`
**Decision**: Either single-node argmax or fused argmax, based on threshold
**Output**: Class index per sample

**Communication cost**:
- If threshold met (no fuse): 0 bits (local only)
- If threshold not met: same as always_fuse

**Key insight**: High confidence → local specialist is reliable → skip fusion. Low confidence → uncertainty is high → fuse for diversity.

---

### Policy 4: `margin_router`

**Description**: If the prediction margin (top1 - top2 logit) exceeds a threshold, use local prediction. Otherwise, fuse.

**Margin definition**: `top1_logit - top2_logit` per sample (from sorted logits).

**Decision rule**:
```
margin = sorted_logits[:, -1] - sorted_logits[:, -2]  # top1 - top2
if margin.mean() >= threshold:
    return argmax(local_logits)
else:
    return argmax(mean(all_node_logits))
```

**Thresholds to test**: 0.1, 0.25, 0.5, 1.0

**Input**: Local node's logits + all nodes' logits
**Decision**: Either local argmax or fused argmax, based on margin threshold
**Output**: Class index per sample

**Communication cost**:
- If margin >= threshold: 0 bits (local only)
- If margin < threshold: same as always_fuse

**Key insight**: Large margin → model is decisive → trust local. Small margin → model is uncertain → fuse for robustness.

---

### Policy 5: `disagreement_trigger`

**Description**: If all nodes predict the same class, use that prediction (no fusion needed). If nodes disagree, fuse.

**Decision rule**:
```
all_predictions = [argmax(node_logits[i], axis=1) for i in all_nodes]
if len(set(all_predictions)) == 1:  # all agree
    return all_predictions[0]  # use any node's prediction
else:
    return argmax(mean(all_node_logits))
```

**Input**: All nodes' logits `{node_id: (N, num_classes)}`
**Decision**: Either unanimous class or fused argmax
**Output**: Class index per sample

**Communication cost**:
- If all agree: 0 bits (each node knows its own prediction, can broadcast class only: log2(num_classes) bits)
- If disagree: same as always_fuse

**Key insight**: Agreement is a signal that the prediction is reliable and fusion is unnecessary. Disagreement indicates complementary information that fusion can exploit.

---

### Policy 6: `specialist_router`

**Description**: Build a per-class reliability table from the validation set. For each predicted class, select the node most likely to be correct for that class.

**Reliability table construction**:
1. Run validation set inference for all nodes
2. For each (node_id, class_id) pair, compute F1 score for that class
3. Table: `reliability[node_id][class_id] = F1_score_for_class_at_node`

**Decision rule**:
```
predicted_class = argmax(local_logits, axis=1)  # from local model
# Select best node for this predicted class
best_node = argmax_node(reliability[node_id][predicted_class])
return argmax(node_logits[best_node])
```

**Input**: All nodes' logits `{node_id: (N, num_classes)}`, plus precomputed `reliability` table
**Decision**: Use the specialist node for the predicted class
**Output**: Class index per sample

**Communication cost**:
- Must receive logits from the selected specialist node (if not self): `bits_per_message`
- If self is specialist: 0 bits

**Key insight**: Different nodes may be specialists for different classes. Node 0 (chest sensor) may excel at "walking" while Node 2 (ankle sensor) excels at "running."

**Validation-set F1 table example** (from Phase 2.12b):
```
Node 0: F1=0.8916
Node 1: F1=0.8705
Node 2: F1=0.8280
```
But these are macro-F1. Per-class F1 would reveal class-specialization patterns.

---

### Policy 7: `oracle_best_node` (Diagnostic Only — NOT Deployable)

**Description**: For each sample, select the node with the highest confidence among nodes that predict the correct class. This is an upper-bound diagnostic.

**Oracle definition**: Uses ground truth to select the best node per sample. This is NOT a real deployment policy — it reveals the theoretical upper bound of node-selection approaches.

**Decision rule**:
```
for each sample n:
    # Find nodes that predict the CORRECT class (requires ground truth at decision time)
    correct_nodes = [i for i in all_nodes if argmax(node_logits[i][n]) == y_true[n]]
    if correct_nodes:
        # Among correct nodes, pick the one with highest confidence
        best_node = argmax_node(max(softmax(node_logits[i])[y_true[n]] for i in correct_nodes))
    else:
        # Fallback: pick highest overall confidence (even if wrong)
        best_node = argmax_node(max_confidence)
    return argmax(node_logits[best_node])
```

**Input**: All nodes' logits + ground truth (for decision, not for output)
**Decision**: Per-sample node selection using ground truth
**Output**: Class index per sample

**Communication cost**: 0 bits if best_node is self, else `bits_per_message`

**Key metric**: `oracle_best_node_f1` vs `always_fuse_f1` reveals how much room there is for intelligent node selection.

**Note**: This policy is a thought experiment / diagnostic. It cannot be deployed because it requires knowing the correct class at decision time. It motivates why specialist_router is interesting — if we can predict which node is correct without looking at ground truth, we get close to this upper bound.

---

### Policy 8: `oracle_comm_decision` (Diagnostic Only — NOT Deployable)

**Description**: For each sample, decide no_comm vs fuse optimally to minimize error. This reveals whether selective communication could theoretically improve over both baselines.

**Oracle definition**: Uses ground truth to decide whether to fuse. This is NOT deployable — it reveals the theoretical benefit of perfect selective communication.

**Decision rule**:
```
for each sample n:
    local_pred = argmax(local_logits[n])
    fuse_pred = argmax(mean(all_node_logits)[n])

    if local_pred == y_true[n]:
        # Local is correct — use no_comm
        return local_pred
    elif fuse_pred == y_true[n]:
        # Fusion is correct — fuse
        return fuse_pred
    else:
        # Both wrong — return either (error already incurred)
        return local_pred
```

**Input**: All nodes' logits + ground truth (for decision, not for output)
**Decision**: Per-sample choice of no_comm vs fuse
**Output**: Class index per sample

**Communication cost**: 0 bits if no_comm, else same as always_fuse

**Key metric**: `oracle_comm_decision_f1` vs `no_comm_f1` vs `always_fuse_f1` reveals the theoretical upper bound of selective communication.

**Note**: This is a diagnostic that answers "what would perfect selective communication look like?" If the oracle shows large gains over both baselines, then investing in learning a good router is worthwhile. If the oracle shows small gains, the problem may be fundamental.

---

## Experiment Design

### Configuration

| Parameter | Value |
|-----------|-------|
| dataset | pamap2 |
| node_view | pamap2_3node |
| model | dscnn |
| num_nodes | 3 |
| epochs | 5 |
| representation | full_logits |
| bits | 8 |
| topology | full |
| limit_train_samples | 2048 |
| limit_test_samples | 1024 |
| seed | 0 |

### Routing Policies to Run

| Policy | Thresholds | Notes |
|--------|------------|-------|
| no_comm | — | R=0 baseline |
| always_fuse | — | Unconditional fusion baseline |
| confidence_router | 0.5, 0.6, 0.7, 0.8, 0.9 | |
| margin_router | 0.1, 0.25, 0.5, 1.0 | |
| disagreement_trigger | — | |
| specialist_router | — | Requires validation-set reliability table |
| oracle_best_node | — | Diagnostic only |
| oracle_comm_decision | — | Diagnostic only |

### Metrics to Collect

For each (policy, threshold) combination:
- **fusion_f1**: Final macro-F1 on test set
- **communication_cost**: bits transmitted per sample
- **local_f1**: F1 if using local-only prediction
- **oracle_f1**: Upper-bound F1 (for oracle policies)

### Analysis

1. **Gap analysis**: `oracle_best_node_f1 - always_fuse_f1` = room for improvement via node selection
2. **Selective vs unconditional**: `oracle_comm_decision_f1` vs `always_fuse_f1` = theoretical benefit of perfect selective communication
3. **Best deployable policy**: Which policy-threshold combination achieves the best F1 vs communication cost tradeoff
4. **Threshold sensitivity**: For confidence_router and margin_router, plot F1 vs threshold to find optimal operating point

---

## Implementation Notes

### Routing Decision Point

The router makes decisions **per-sample** (not per-node or per-batch). This is the finest granularity for selective communication and matches the oracle policies.

### Simulator Integration

The `GossipSimulator` class will be extended with a `RoutingPolicy` enum and a `route()` method:

```python
class RoutingPolicy(Enum):
    NO_COMM = "no_comm"
    ALWAYS_FUSE = "always_fuse"
    CONFIDENCE_ROUTER = "confidence_router"
    MARGIN_ROUTER = "margin_router"
    DISAGREEMENT_TRIGGER = "disagreement_trigger"
    SPECIALIST_ROUTER = "specialist_router"
    ORACLE_BEST_NODE = "oracle_best_node"
    ORACLE_COMM_DECISION = "oracle_comm_decision"

class RoutingGossipSimulator(GossipSimulator):
    def route(self, all_logits: dict[int, np.ndarray]) -> np.ndarray:
        """Apply routing policy to select final predictions."""
        policy = self.routing_policy
        if policy == RoutingPolicy.NO_COMM:
            return self._route_no_comm(all_logits)
        elif policy == RoutingPolicy.ALWAYS_FUSE:
            return self._route_always_fuse(all_logits)
        # ... etc
```

### Reliability Table for specialist_router

The reliability table is computed from the **validation set** (not test set) to avoid leakage:

```python
def compute_reliability_table(
    val_logits: dict[int, np.ndarray],  # {node_id: (N_val, num_classes)}
    val_labels: np.ndarray,               # (N_val,)
    num_classes: int,
    num_nodes: int,
) -> dict[int, dict[int, float]]:
    """Compute per-class F1 for each node."""
    reliability = {node_id: {} for node_id in range(num_nodes)}
    for node_id in range(num_nodes):
        preds = np.argmax(val_logits[node_id], axis=1)
        for class_id in range(num_classes):
            f1 = f1_score_macro_class(val_labels, preds, class_id)
            reliability[node_id][class_id] = f1
    return reliability
```

### Communication Cost Estimation

For deployable policies (not oracles), communication cost depends on whether fusion occurs:

| Policy | Decision | Communication Cost |
|--------|----------|-------------------|
| no_comm | Local only | 0 bits |
| always_fuse | Always fuse | `num_nodes * bits_per_message` |
| confidence_router | Conditional | 0 or fuse cost |
| margin_router | Conditional | 0 or fuse cost |
| disagreement_trigger | Conditional | 0 or fuse cost |
| specialist_router | Always select best | 0 if self is best, else `bits_per_message` |

### Expected Outcomes

Based on Phase 2.13 findings:

1. **no_comm**: F1 ~0.884 (baseline)
2. **always_fuse**: F1 ~0.871 (degradation from Phase 2.13)
3. **oracle_best_node**: Expected F1 ~0.89-0.90 (upper bound, shows if node selection helps)
4. **oracle_comm_decision**: Expected F1 ~0.89-0.90 (upper bound of selective communication)
5. **specialist_router**: Expected to outperform always_fuse if per-class specialization is real
6. **confidence_router/margin_router**: Intermediate performance, threshold-dependent

If oracle policies show large gains (>2% over always_fuse), then Phase 2.15 should focus on learning the routing decision. If oracle gains are small, the issue is fundamental (nodes make similar errors).

---

## References

- Phase 2.13 results: `docs/planning/phase2_13_results.md`
- Phase 2.12b results: `docs/planning/phase2_12b_results.md`
- GossipSimulator: `swarm_sense/protocols/gossip/simulator.py`
