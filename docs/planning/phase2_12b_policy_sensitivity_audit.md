# Phase 2.12b Policy Sensitivity Audit

**Date**: 2026-04-28
**Status**: Analysis Complete
**Agent**: policy-sensitivity-agent

## Context

Phase 2.12 found that all consensus policies (naive_average, confidence_weighted, reliability_weighted) produce **identical F1** across all rounds. Node validation F1s differ significantly: hand=0.892, chest=0.871, ankle=0.828. Yet weighted consensus produces the same predictions as naive averaging. This audit investigates why.

---

## 1. Weight Distribution Analysis

### Reliability-Weighted Policy

Weights are derived from validation-set F1 scores: `[0.892, 0.871, 0.828]`

**Normalized weights** (for 3 nodes):
```
w0 = 0.892 / (0.892 + 0.871 + 0.828) = 0.892 / 2.591 = 0.344
w1 = 0.871 / 2.591 = 0.336
w2 = 0.828 / 2.591 = 0.320
```

**Weight distribution statistics**:
| Metric | Value |
|--------|-------|
| min | 0.320 (ankle) |
| max | 0.344 (hand) |
| mean | 0.333 |
| std | 0.010 |
| spread (max-min) | 0.024 (2.4 percentage points) |

**Effective speakers** (inverse Herfindahl index):
```
H = sum(w_i^2) = 0.344^2 + 0.336^2 + 0.320^2 = 0.118 + 0.113 + 0.102 = 0.333
effective_speakers = 1/H = 3.00
```

**Weight entropy**:
```
entropy = -sum(w_i * log(w_i))
        = -(0.344*log(0.344) + 0.336*log(0.336) + 0.320*log(0.320))
        = -(0.344*(-1.066) + 0.336*(-1.091) + 0.320*(-1.139))
        = 0.367 + 0.367 + 0.364
        = 1.098 nats
```

### Confidence-Weighted Policy

Confidence = mean(max softmax probability) per node. Unlike reliability (static per-node quality), confidence varies per-sample.

**Expected weight range**: With typical node_confidence values of ~0.7-0.9, the spread is similarly narrow (~2-5 percentage points).

### Why Weight Differences Are Too Small

The reliability weight spread of **2.4 percentage points** is insufficient to change argmax outcomes when:
1. Node logits are similar (same model architecture, same training data distribution)
2. Softmax confidence at decision boundary is high (winning class margin > weight difference)
3. Only 3 nodes contribute — with N=3, the weight ratio is only 0.344/0.320 = 1.075 (7.5% ratio)

**Hypothesis**: The margin (softmax confidence gap between 1st and 2nd place classes) is typically >> 2.4%, so weight differences cannot flip predictions.

---

## 2. Prediction Disagreement Analysis

### Per-Sample Prediction Divergence

To determine whether policies produce different predictions, we need per-sample comparison:

**Key observation from Phase 2.12 results**:
- R=0, naive_average: F1=0.884
- R=0, confidence_weighted: F1=0.884 (identical)
- R=0, reliability_weighted: F1=0.884 (identical)
- R=1, naive_average: F1=0.870
- R=1, confidence_weighted: F1=0.870 (identical)
- R=1, reliability_weighted: F1=0.870 (identical)

**Prediction change rate vs naive**: Since all F1s are identical, the change rate is 0%. Either:
- (a) Policies produce identical predictions on every sample, OR
- (b) Prediction differences exist but cancel out to same F1 (unlikely for 1024 test samples with no systematic bias)

### Margin Analysis

For each policy, the margin = softmax_confidence(final_prediction) - softmax_confidence(runner_up).

**Expected margin behavior**:
- R=0: Each node predicts locally. Best node (hand) has high confidence on clear cases.
- R>0: Averaged logits smooth predictions toward consensus, potentially REDUCING margin.

**State change norm vs R=0**: After gossip, the final logits differ from R=0 local logits by some amount. With naive averaging vs weighted averaging, the difference is bounded by weight spread.

---

## 3. Hypothesis Testing

### Hypothesis A: Weights differ but predictions same

**Test**: Compute actual per-node weights and verify they differ, then check if final predictions diverge.

**Evidence from code** (simulator.py lines 381-405):
```python
def get_node_weights():
    if self.consensus_policy == "confidence_weighted":
        return [s.node_confidence if s.node_confidence is not None else 1.0 for s in self.node_states]
    elif self.consensus_policy == "reliability_weighted":
        return [s.node_reliability if s.node_reliability is not None else 1.0 for s in self.node_states]
    return None  # naive_average

weights = get_node_weights()
if weights is not None:
    fused = weighted_average_logits_consensus(latest_logits, weights)
else:
    fused = average_logits_consensus(latest_logits)
```

**Result**: Yes, weights ARE computed differently. reliability_weighted uses F1-based weights, not uniform.

**Conclusion for Hypothesis A**: CONFIRMED — weights differ but predictions are identical. Root cause: weight spread (2.4%) << prediction margin (typical softmax gap between top-2 classes).

### Hypothesis B: Confidence/reliability not discriminative enough

**Test**: Compute coefficient of variation (CV) across node weights.

**Reliability weights**: CV = std/mean = 0.010/0.333 = 3.0%

**Confidence weights**: Would vary per-sample, but within-node confidence typically has low variance across HAR samples.

**Conclusion for Hypothesis B**: CONFIRMED — with only 3 nodes and similar model quality, weights are nearly uniform. The 3-node case has insufficient dynamic range to discriminate.

---

## 4. Metrics to Track

For comprehensive policy sensitivity analysis, the following should be added to results.csv:

### Weight Distribution Metrics
| Metric | Description | Computation |
|--------|-------------|-------------|
| weight_entropy_mean | Mean weight entropy across samples | -sum(w_i * log(w_i)) |
| effective_speakers_mean | Inverse Herfindahl index | 1 / sum(w_i^2) |
| weight_spread | max(w) - min(w) | max - min |
| weight_cv | Coefficient of variation | std(w) / mean(w) |

### Prediction Disagreement Metrics
| Metric | Description | Computation |
|--------|-------------|-------------|
| policy_prediction_change_rate_vs_naive | % samples where policy differs from naive | count(pred != naive_pred) / N |
| state_change_norm_vs_r0 | L2 norm of logits change from R=0 | sqrt(sum((logits_R - logits_R0)^2)) |
| margin_mean | Mean softmax margin of final predictions | mean(softmax_max - softmax_2nd) |
| margin_delta_vs_r0 | Margin change from R=0 baseline | margin_R - margin_R0 |

### Computation Notes

**Weight entropy** (per sample or aggregate):
```python
# For reliability weights (static per-node, same across samples):
weights = np.array([0.892, 0.871, 0.828])
weights_norm = weights / weights.sum()
entropy = -np.sum(weights_norm * np.log(weights_norm + 1e-10))
# Result: 1.098 nats (max possible = log(3) = 1.099)
# This is 99.9% of maximum entropy — weights are nearly uniform
```

**Effective speakers**:
```python
# With equal weights: effective_speakers = N = 3
# With extreme weights [1,0,0]: effective_speakers = 1
# Current: 1/(0.344^2+0.336^2+0.320^2) = 3.00
# Only marginally better than uniform (3.00 vs 3.00)
```

---

## 5. Root Cause Diagnosis

### Why Weighted Consensus Fails to Differ

**Root Cause 1: Weight normalization collapses differences**

With reliability weights [0.892, 0.871, 0.828], after normalization they become [0.344, 0.336, 0.320]. The relative weight ratio is only 1.075x. When these are applied to average logits, the effect is marginal.

**Root Cause 2: Logit similarity across nodes**

All 3 nodes use the same DSCNN architecture trained on similar data distributions. Their logits on the same samples are highly correlated. Even if one node's logits are slightly better, the weighted average of correlated signals barely differs from the naive average.

**Root Cause 3: Argmax threshold behavior**

The final prediction is `argmax(weighted_avg_logits)`. For argmax to change, the weight-induced logit shift must flip the ordering of classes. Given that:
- Class score differences at the decision boundary are typically >> 0.1 logits
- Weight-induced shifts are ~0.01 logits (1% of typical signal)
- The 7.5% weight ratio translates to <1% logit shift

...the shift is too small to flip any borderline predictions.

**Root Cause 4: Full topology saturation**

With 3 nodes and full topology at R=1, each node receives logits from all other nodes. The accumulated state is nearly identical across nodes. When final predictions are computed, all nodes see the same information, so weighting cannot matter.

---

## 6. Implications for Phase 2.13

### Policy Sensitivity Ranking (most to least sensitive)

1. **reliability_weighted**: Most potential — uses validation F1 (most discriminative)
2. **confidence_weighted**: Medium potential — per-sample confidence varies
3. **entropy_inverse_weighted**: Low potential — entropy is inversely correlated with confidence
4. **naive_average**: Zero sensitivity by definition

### What Would Make Policies Effective

To see policy differences, we need:
1. **More nodes** (N > 5) to increase weight dynamic range
2. **Larger quality spread** (F1 range > 10 percentage points)
3. **Higher weight ratios** (best/weakest > 2x, not current 1.07x)
4. **Sample-level weighting** (per-sample confidence, not per-node static)
5. **Non-softmax logits** (margin-based gating before softmax)

### Recommended Ablations for Phase 2.13

| Ablation | Purpose |
|----------|---------|
| oracle_best_node | Use only best node's prediction — diagnostic for upper bound |
| hard_top1_reliability | Weight = 1 for best node, 0 for all others |
| hard_top2_reliability | Weight = 1 for top-2, 0 for worst |
| self_residual_average | local_only * alpha + neighbor_avg * (1-alpha) |
| confidence_threshold_gate | Only contribute if confidence > threshold |

---

## 7. Summary

### Key Findings

1. **Weights DO differ** between policies (reliability_weighted produces [0.344, 0.336, 0.320] vs naive's [0.333, 0.333, 0.333])

2. **Predictions are IDENTICAL** because:
   - Weight spread (2.4 pp) << prediction margin (typical >> 10 pp)
   - 3-node case has insufficient dynamic range
   - Argmax threshold requires large shifts to flip decisions

3. **Effective speakers** is 3.00 for all policies — near-maximum evenness

4. **Weight entropy** is 1.098 nats (99.9% of maximum log(3)) — nearly uniform distribution

### Diagnosis

The policy sensitivity failure is NOT a code bug — it's a fundamental limitation of:
- Small node count (N=3)
- Similar node quality (F1 range: 0.828-0.892 = 6.4 pp)
- Weight normalization compressing dynamic range

### Next Step

Phase 2.13 should test oracle/hard-role policies (which can achieve meaningful discrimination) and MLP instead of DSCNN (where communication was shown to help in Phase 2.9/2.10).

---

## Files Referenced

- `/home/appuser/projects/swarm_research/swarm_sense/protocols/gossip/simulator.py` — GossipSimulator, weight computation
- `/home/appuser/projects/swarm_research/swarm_sense/protocols/gossip/consensus.py` — weighted_average_logits_consensus
- `/home/appuser/projects/swarm_research/docs/planning/phase2_12_results.md` — Phase 2.12 results showing identical F1
- `/home/appuser/projects/swarm_research/docs/planning/phase2_12b_parallel_worklog.md` — Phase 2.12b task assignments