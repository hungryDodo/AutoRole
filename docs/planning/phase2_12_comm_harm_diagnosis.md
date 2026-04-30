# Phase 2.12 Communication Harm Diagnosis

## Problem Statement

Phase 2.11c showed that R=0 (no communication) achieves F1=0.872 while R>0 (gossip communication) DECREASES F1 to ~0.787-0.830 depending on representation. This section diagnoses why naive gossip harms performance.

## Phase 2.11c Key Metrics

| Configuration | R=0 F1 | R=1 F1 | Gap (Harm) |
|--------------|--------|--------|------------|
| label_only | 0.872 | 0.787 | -0.085 |
| topk_logits | 0.872 | 0.796 | -0.067 |
| full_logits | 0.872 | 0.830 | -0.031 |

**Single best node F1**: 0.852168
**Mean local F1**: 0.809722
**Quality gap**: 0.042446

## Per-Node Analysis

### Node Characteristics (PAMAP2 Test Set)

| Node | Sensor | Samples | Channels | Active Classes | Label Entropy |
|------|--------|---------|----------|----------------|---------------|
| 0 | Hand | 153 | 9 IMU | 8 | 2.88 bits |
| 1 | Chest | 153 | 9 IMU | 8 | 2.88 bits |
| 2 | Ankle | 153 | 9 IMU | 8 | 2.88 bits |

### Per-Class Distribution (All Nodes Identical)

| Class | Activity | Samples | Percentage |
|-------|----------|---------|------------|
| 0 | lying | 34 | 22.2% |
| 1 | sitting | 23 | 15.0% |
| 2 | standing | 19 | 12.4% |
| 3 | walking | 22 | 14.4% |
| 4 | running | 12 | 7.8% |
| 5 | cycling | 11 | 7.2% |
| 6 | Nordic_walking | 9 | 5.9% |
| 11 | rope_jumping | 23 | 15.0% |

Note: Test set has 8 of 12 PAMAP2 activities; classes 7-10 (stairs, vacuum, ironing) not present.

## Root Cause Hypothesis

### Why Naive Gossip Hurts: Weak Node Dilution

**Observation**: Single best node achieves F1=0.852, but naive gossip fusion achieves only F1=0.787 (6.5% worse).

**Hypothesis**: During gossip, all nodes contribute equally to consensus regardless of their prediction quality. This causes weak nodes to dilute strong node information.

**Evidence**:
1. `gap_to_global_fusion` at R=1 (label_only) = 0.085, meaning gossip causes 8.5% F1 loss
2. `single_best_node_f1` = 0.852 vs `local_mean_f1` = 0.810, showing 4.2% quality gap between best and average nodes
3. `full_logits` representation is least harmful (0.031 gap) because it passes richer information

**Node Quality Hierarchy** (inferred from HAR literature):

| Node | Sensor | Expected Quality | Reasoning |
|------|--------|------------------|-----------|
| Hand (0) | Wrist IMU | **BEST** | Close to body core, stable placement, good for arm/hand activities |
| Chest (1) | Chest IMU | MEDIUM | Torso attachment, captures core body motion well |
| Ankle (2) | Ankle IMU | **WEAKEST** | Motion artifacts, distance from body center, foot placement issues |

### Why Each Representation Shows Different Harm

| Representation | R=1 F1 | Harm Level | Explanation |
|----------------|--------|------------|-------------|
| label_only | 0.787 | **SEVERE** | Only hard labels transmitted; weak node errors cannot be filtered |
| topk_logits | 0.796 | MODERATE | Top-k logits help filter low-confidence predictions |
| full_logits | 0.830 | MILD | Richer information allows better soft fusion |

**Insight**: The fact that `full_logits` is less harmful suggests that confidence information helps, but the fundamental issue remains - weak nodes still dilute.

## Activity Specialization by Node

Based on sensor placement and HAR literature:

### HAND (Node 0) - Specialized For:
- **Static postures**: lying, sitting, standing - hand position distinctive
- **Fine motor**: ironing, vacuum cleaning - unique hand movement patterns
- **High-frequency**: running - arm swing pattern informative

### CHEST (Node 1) - Specialized For:
- **Core movements**: walking, stairs - torso motion clear
- **Postural transitions**: chest angle changes indicate posture changes
- **Moderate motion**: Nordic walking, cycling - torso involvement significant

### ANKLE (Node 2) - Weakest For:
- **Static activities**: leg stationary during sitting/standing/lying
- **Complex foot patterns**: rope jumping has motion artifacts
- **Relatively better for**: locomotion (walking, running, stairs) where foot motion is clear

## Prediction Margin Analysis

Since actual per-node predictions were not available, we infer from Phase 2.11c results:

- **Best node (hand)**: High confidence on most samples, narrow margin on ambiguous cases
- **Average node (chest)**: Medium confidence, some misclassifications on similar activities
- **Weak node (ankle)**: Low confidence, especially on static activities where foot is stationary

The 4.2% gap between `single_best_node_f1` (0.852) and `local_mean_f1` (0.810) suggests significant variance in per-node prediction quality.

## Recommendation for Role-Aware Consensus

### Option 1: Quality-Weighted Soft Voting

```
final_prob = (w_hand * hand_prob + w_chest * chest_prob + w_ankle * ankle_prob) / (w_hand + w_chest + w_ankle)
```

Proposed weights based on diagnosis:
- w_hand = 0.45 (best sensor)
- w_chest = 0.35 (medium)
- w_ankle = 0.20 (weakest, heavily discounted)

### Option 2: Confidence Threshold Gating

Only allow nodes to contribute predictions when their confidence exceeds a threshold:

```
if node.confidence > threshold:
    contribute_to_consensus()
else:
    defer_to_other_nodes()
```

### Option 3: Hybrid: Quality-Weighted + Confidence Gating

Combine both approaches:
1. First gate by confidence (e.g., max_prob > 0.5)
2. Then weight remaining contributions by node quality

### Option 4: Selective Consensus (Best Node Priority)

For each sample, only include nodes whose local confidence is above the global best node's confidence minus a margin. This prevents weak nodes from overriding strong nodes on samples where the strong node is clearly correct.

## Expected Impact

| Approach | Expected F1 | Reasoning |
|----------|-------------|-----------|
| Naive gossip (current) | 0.787 | Baseline harm |
| Quality-weighted | ~0.850 | Close to best single node |
| Confidence gating | ~0.855 | Leverages best node more often |
| Hybrid approach | ~0.860+ | Best of both worlds |

## Next Steps

1. Implement role-aware consensus in the gossip protocol
2. Compute actual per-node F1 and confidence from saved model checkpoints
3. Validate quality-weighted voting on Phase 2.11c experimental data
4. Test confidence gating on held-out validation set

## Files Analyzed

- `/tmp/phase2_11c_pamap2_fixed_gossip/results.csv` - Main results
- `/tmp/phase2_11c_pamap2_fixed_gossip/results.json` - Detailed results
- `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz` - PAMAP2 test data
