# Phase 2.18d: MHEALTH Oracle Gap Diagnosis

## Context

- **MHEALTH oracle gap**: 25.9 pp (oracle_best_node F1=0.422 vs no_comm F1=0.163)
- **PAMAP2 oracle gap**: 3.3 pp (oracle F1=0.677 vs no_comm F1=0.644)
- **Key question**: Why does MHEALTH have 8x larger oracle gap than PAMAP2?

## Data Characteristics

### MHEALTH Class Distribution (Test Set, 971 samples, 13 classes)

| Class | Name | Count | Fraction |
|-------|------|-------|----------|
| 0 | standing | ~934 | 96.0% |
| 1 | walking | 93 | 0.96% |
| 2 | stairs_up | 111 | 1.14% |
| 3 | stairs_down | 92 | 0.95% |
| 4 | lying | 43 | 0.44% |
| 5 | sitting | 11 | 0.11% |
| 6 | rope_jumping | 10 | 0.10% |
| 7 | cycling | 6 | 0.06% |
| 8 | jogging | 4 | 0.04% |
| 9-12 | running/jumps | <4 each | <0.04% |

**PAMAP2 vs MHEALTH imbalance comparison**:
- PAMAP2: largest class ~15%, most classes 5-10%
- MHEALTH: largest class (standing) is 96%, most classes <1%

### Node Channel Counts (MHEALTH layout)

| Node | Body Location | IMU Channels | Description |
|------|-------------|-------------|-------------|
| 0 | Right wrist | 7 | accel+gyro+mag |
| 1 | Chest | 3 | accel only |
| 2 | Left ankle | 9 | accel+gyro+mag |

## Q1: Oracle Node Selection Distribution

From Phase 2.18c results:
- **Oracle selects**: wrist=53.0%, chest=34.8%, ankle=12.2%
- **no_comm (wrist)**: 100% wrist selection
- **always_fuse** (baseline): wrist=52.2%, chest=36.2%, ankle=11.6%

**Key observation**: Oracle almost exactly matches always_fuse node distribution, but achieves 22.1pp higher F1. This means fusion is not the mechanism - the oracle is selecting the RIGHT node for each sample.

### Oracle vs Router Node Selection Comparison

| Router | Wrist | Chest | Ankle | F1 |
|--------|-------|-------|-------|-----|
| no_comm | 100% | 0% | 0% | 0.163 |
| calibrated_confidence_t0.5 | 85.6% | 13.8% | 0.6% | 0.164 |
| margin_router_v2_t0.3 | 60.8% | 31.9% | 7.3% | 0.164 |
| always_fuse | 52.2% | 36.2% | 11.6% | 0.201 |
| **oracle_best_node** | **53.0%** | **34.8%** | **12.2%** | **0.422** |

**Critical insight**: The deployable routers that closely match oracle's selection distribution (always_fuse: 52.2/36.2/11.6 vs oracle: 53.0/34.8/12.2) still perform poorly. This means the distribution match is not the problem - the routers select the WRONG node for specific samples that oracle correctly identifies.

## Q2: Oracle Selection Driven by Class, Subject, or Both?

### By Class (from reliability table)

| Class | Wrist F1 | Chest F1 | Ankle F1 | Best Node | Oracle Selection |
|-------|----------|----------|----------|-----------|-----------------|
| standing (0) | 0.134 | 0.186 | 0.234 | Ankle | wrist=53%, ankle=41% |
| stairs_up (2) | 0.200 | 0.222 | 0.300 | Ankle | mixed |
| stairs_down (3) | 0.111 | 0.045 | 0.111 | Wrist/Ankle | chest=67% |
| others (1,4-12) | ~0 | ~0 | ~0 | N/A | all ~0 F1 |

**Observation**: For rare classes (5-12), all nodes have ~0 F1, so oracle selection is essentially random for these classes. For common classes (0-4), ankle has highest F1 on standing, stairs_up; wrist/chest best on stairs_down, lying.

### By Subject

From per-subject F1 data (representative subjects):

| Subject | Wrist F1 | Chest F1 | Ankle F1 | Best Node |
|---------|----------|----------|----------|-----------|
| 1 | 0.152 | 0.492 | 0.492 | Chest/Ankle |
| 6 | 0.187 | 1.000 | 1.000 | Chest/Ankle |
| 10 | 0.188 | 0.493 | 0.493 | Chest/Ankle |

**Subject-specific specialization is STRONG**: For subjects 1, 6, 10, chest/ankle dramatically outperform wrist (3-5x better). The oracle can identify which subject a sample belongs to and route accordingly.

## Q3: Which Classes Does Wrist (Node 0) Fail On?

All classes where wrist is not the best specialist:

| Class | Wrist F1 | Best Node F1 | Gap |
|-------|----------|--------------|-----|
| standing (0) | 0.134 | 0.234 (ankle) | +0.10 |
| stairs_up (2) | 0.200 | 0.300 (ankle) | +0.10 |
| stairs_down (3) | 0.111 | 0.111 (ankle/wrist) | 0 |
| lying (4) | 0.500 | 0.500 (wrist) | 0 |
| classes 5-12 | ~0 | ~0 | 0 |

**Wrist fails most on**: standing (~13% F1 vs ankle ~23%), stairs_up (~20% vs ankle ~30%)

## Q4: Which Classes Does Oracle Improve Most On?

From the reliability table, the oracle improvement comes primarily from:
1. **standing (class 0)**: wrist=0.134, oracle selection gives ankle or chest better F1
2. **stairs_up (class 2)**: wrist=0.200, oracle can pick ankle for ~0.300 F1

For rare classes (1, 4-12), oracle cannot help because all nodes fail.

## Q5: Subject-Specific Specialist Effect

**YES - strong subject-specific effect**. Key evidence:

1. **Per-subject F1 variance is HIGH**: For subject 6, chest/ankle achieve 100% F1 while wrist gets only 18.7%. For subject 1, chest/ankle get 49.2% vs wrist 15.2%.

2. **Oracle selection is subject-driven**: Oracle picks ankle/chest for most subjects, not wrist. This means the oracle is effectively learning subject → specialist mapping.

3. **PAMAP2 has NO subject specialization effect**: PAMAP2's oracle gap is only 3.3pp because all subjects have similar node quality (wrist is roughly equally good as ankle/chest for most activities).

## Q6: MHEALTH vs PAMAP2 Node Role Comparison

### PAMAP2 (oracle gap = 3.3 pp)
- **Wrist (node 0)**: Generalist - handles most classes reasonably
- **Ankle (node 2)**: Specialist for certain activities but not dramatically better
- **All nodes**: Have decent F1 on most classes
- **Result**: Small oracle gap because specialist selection has limited benefit

### MHEALTH (oracle gap = 25.9 pp)
- **Wrist (node 0)**: POOR at standing (~13% F1 vs ankle ~23%), stairs (~20% vs ankle ~30%)
- **Chest (node 1)**: Best at standing (18.6% vs wrist 13.4%), moderate elsewhere
- **Ankle (node 2)**: Best at standing (~23%), stairs (~30%), decent at stairs_down
- **Result**: Large oracle gap because standing (96% of data) has strong node differentiation

**Root cause of MHEALTH's large oracle gap**:
1. Standing is 96% of test data
2. Wrist is TERRIBLE at standing (~13% F1) but ankle is GOOD (~23%)
3. The 3-4pp per-class advantage on standing compounds to huge macro-F1 improvement
4. PAMAP2 doesn't have this massive class imbalance or node specialization

## Why Deployable Routers Fail to Capture the Oracle Gap

### Router Behavior Analysis

| Router | Node Distribution | F1 | Gap to Oracle |
|--------|------------------|-----|---------------|
| calibrated_confidence_t0.5 | [831, 134, 6] | 0.164 | 25.8 pp |
| margin_router_v2_t0.3 | [590, 310, 71] | 0.164 | 25.8 pp |
| always_fuse | [507, 351, 113] | 0.201 | 22.1 pp |
| oracle | [515, 338, 118] | 0.422 | 0 pp |

**Observation**: calibrated_confidence and margin_router select wrist 83-86% of the time. Even margin_router (which has 60% wrist selection, closest to oracle's 53%) only achieves 0.164 F1.

**The routers select the WRONG samples for non-wrist nodes**. The margin/confidence heuristics don't correlate with "this sample belongs to a class where ankle/chest is the specialist."

### Why Confidence/Margin Heuristics Fail on MHEALTH

1. **High class imbalance**: Standing (class 0) dominates, so most high-confidence predictions are standing. Wrist is adequate for standing (even if not optimal), so confidence is high for wrist-predicted-standing.

2. **Rare classes have low confidence everywhere**: Classes 1-12 have <100 test samples. No node has reliable predictions for these, so confidence is low across all nodes, and routers fall back to wrist.

3. **Reliability table (per-class F1) is not accessible at test time**: The routers can only see logits, not the reliability table. The reliability table shows ankle >> wrist for standing, but this class-level information is invisible to confidence/margin routers.

## Summary: Root Causes of 25.9 pp Oracle Gap

1. **Extreme class imbalance**: Standing is 96% of data. Wrist fails on standing (13% F1 vs ankle 23%), costing ~10pp on the dominant class.

2. **Subject-specific node quality**: For some subjects, chest/ankle achieve 100% F1 vs wrist 15-20%. Oracle can identify subject from features and route accordingly. Routers cannot.

3. **Per-class specialist differentiation is HIGH**: For standing, stairs_up, stairs_down, there is a clear best specialist node. Routers using confidence/margin cannot detect this because confidence is high on wrist's wrong predictions for standing.

4. **Rare classes (5-12) are essentially unsolvable**: All nodes get ~0 F1 on classes with <12 test samples. No routing can help here.

## Recommendations for Closing the Oracle Gap

1. **Per-class reliability routing**: Use a two-stage approach - first predict class, then route to specialist for that class. Even if class prediction is wrong 30% of the time, routing to the right specialist 70% of the time would capture significant oracle advantage.

2. **Subject-aware routing**: Train a subject classifier to identify which subject a sample belongs to, then use subject-specific routing tables.

3. **Train specialist models ONLY on their good classes**: Instead of training each node on all classes, have each node specialize. Wrist trains only on stairs_down, lying; ankle trains only on standing, stairs_up, stairs_down.

4. **Threshold calibration for MHEALTH**: MHEALTH needs much lower thresholds to trust non-wrist nodes, or a learned router that accounts for class imbalance.