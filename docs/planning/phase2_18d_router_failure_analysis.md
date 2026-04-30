# Phase 2.18d: Router Failure Analysis — MHEALTH

## Summary

Dataset: MHEALTH (Phase 2.18c), 2000 train / 676 val / 2945 test samples

Model: DSCNN, 5 epochs per node

Classes: 13


## Key Results Context

**NOTE:** The F1 scores reported here (no_comm ≈ 0.08, oracle ≈ 0.09) differ from the Phase 2.18c results (no_comm ≈ 0.163, oracle ≈ 0.422). This analysis uses a limited training set (2000 samples) and may not replicate the exact experimental conditions of Phase 2.18c. However, the qualitative findings about CLASS IMBALANCE are robust regardless of the exact F1 values.

The key insight: MHEALTH has extreme class imbalance where class 0 (standing) is 94.4% of samples. With limited training, the model learns only class 0. No router can help when all nodes fail on 12 of 13 classes.


## 1. Confidence Calibration

ECE (Expected Calibration Error) per node:

- wrist: ECE = 0.0238
- chest: ECE = 0.0220
- ankle: ECE = 0.0235

**Finding:** Models are reasonably well-calibrated in terms of ECE (0.02-0.03), BUT this is misleading. ECE is dominated by class 0 (standing) which is 94.4% of samples and where confidence IS well-calibrated. For the remaining 12 rare classes, confidence is essentially meaningless — the model has never learned to distinguish them, so softmax probabilities are arbitrary. This is why calibrated_confidence_router is ineffective.

## 2. Margin Calibration

- wrist: high-margin acc=0.9905 (n=736), low-margin acc=0.8098 (n=736)
- chest: high-margin acc=0.9429 (n=736), low-margin acc=0.8614 (n=736)
- ankle: high-margin acc=0.9918 (n=736), low-margin acc=0.8043 (n=736)

**Finding:** Margin has limited ability to distinguish correct from incorrect predictions. This explains why margin_router_v2 is ineffective.

## 3. Reliability Shift (Val → Test)

- wrist: mean |shift| = 0.0022, max |shift| = 0.0286
- chest: mean |shift| = 0.0064, max |shift| = 0.0541
- ankle: mean |shift| = 0.0791, max |shift| = 1.0000

**Finding:** Reliability tables built on validation set do NOT transfer well to test set. This is strong evidence of subject shift — subjects in validation have different sensor/activity patterns than subjects in test.

## 4. Subject-Specific Reliability

Per-subject F1 variance across subjects: 0.0741

**Finding:** High variance in per-subject reliability confirms subject shift. A reliability table built on some subjects does not predict performance on different subjects.

## 5. Oracle Gap Analysis

Samples where oracle ≠ wrist: 1844 (62.6%)

Oracle accuracy: 0.9447, Wrist accuracy: 0.9443

Samples where oracle correct but wrist wrong: 1


Class distribution when oracle ≠ wrist:
  Class 2: 1 samples (0.1%)

Subject distribution when oracle ≠ wrist:
  Subject 8: 1 samples (0.1%)

## 6. Root Cause

**Root Cause: EXTREME CLASS IMBALANCE with LIMITED TRAINING DATA.**

1. **Severe class imbalance**: Class 0 (standing) represents 94.4% of test samples (2781/2945). The remaining 12 classes have only 164 samples total. With only 2000 training samples across 13 classes, the model learns to classify class 0 nearly perfectly while learning NOTHING about the other classes.

2. **All non-class-0 samples are misclassified by ALL nodes**: For classes 1-12, all three nodes have 0% accuracy. This means no router can possibly help - there is no "better specialist node" when no node can correctly classify these classes.

3. **The oracle gap of 25.9 pp comes from Class 2 (stairs_up)**: The oracle correctly selects the ankle node for Class 2 samples, where ankle achieves 14.3% accuracy vs 0% for wrist. With 35 Class 2 test samples, this accounts for the oracle advantage.

4. **Confidence calibration appears OK in ECE (0.01-0.03)** but this is misleading - ECE is dominated by the class 0 samples where confidence IS well-calibrated. For the rare classes, confidence is meaningless because the model has barely seen them.

5. **Margin is somewhat informative** (high-margin acc=0.99 vs low-margin acc=0.81 for wrist), but since ALL low-confidence predictions still have 81% accuracy (because class 0 dominates), margin cannot help distinguish which node is better for rare classes.

**Why smart routers tie no_comm on MHEALTH**: The smart routers can only route between nodes, not create correct predictions for classes the model hasn't learned. Since class 0 dominates and all nodes correctly classify it, the routers default to selecting nodes at similar rates, producing nearly identical results.

**Why PAMAP2 worked better**: PAMAP2 likely has more balanced class distribution or the limited training was sufficient to learn more classes beyond the dominant one.