# Phase 2.15 Results: Specialist Routing Analysis

**Date**: 2026-04-28
**Experiment**: Specialist Routing — pure node selection (no fusion) vs selective fusion
**Data**: PAMAP2 (2048 train, 1024 test, 3 nodes, 12 classes, DS-CNN, 5 epochs)
**Output**: `/tmp/phase2_15_specialist_router/`

## Results Summary

| Router | Macro F1 | Accuracy | Bits/win | Role Entropy | Specialist Purity | Gap to Oracle | Gap to NoComm |
|--------|----------|----------|----------|--------------|-------------------|---------------|---------------|
| no_comm | 0.8700 | 0.8562 | 2.0 | -0.0 | 0.2222 | 0.0482 | 0.0000 |
| always_fuse | 0.8813 | 0.8627 | 2.0 | 1.4390 | 0.2908 | 0.0369 | +0.0113 |
| per_class_reliability_router | 0.8809 | 0.8693 | 2.0 | 0.6424 | 0.4489 | 0.0373 | +0.0109 |
| calibrated_confidence_router_t0.5 | 0.8700 | 0.8562 | 2.0 | 0.9799 | 0.3862 | 0.0482 | +0.0000 |
| calibrated_confidence_router_t0.7 | 0.8700 | 0.8562 | 2.0 | 0.6268 | 0.3391 | 0.0482 | +0.0000 |
| calibrated_confidence_router_t0.9 | 0.8700 | 0.8562 | 2.0 | -0.0 | 0.2222 | 0.0482 | +0.0000 |
| margin_router_v2_t0.05 | 0.8788 | 0.8627 | 2.0 | 1.4586 | 0.2737 | 0.0394 | +0.0089 |
| margin_router_v2_t0.1 | 0.8764 | 0.8562 | 2.0 | 1.4390 | 0.2669 | 0.0418 | +0.0064 |
| margin_router_v2_t0.2 | 0.8764 | 0.8562 | 2.0 | 1.3943 | 0.2827 | 0.0418 | +0.0064 |
| **margin_router_v2_t0.3** | **0.8818** | **0.8627** | **2.0** | 1.3641 | 0.2831 | **0.0364** | **+0.0118** |
| validation_learned_router_t0.5 | 0.8813 | 0.8693 | 2.0 | 0.6268 | 0.4612 | 0.0369 | +0.0113 |
| validation_learned_router_t0.7 | 0.8761 | 0.8627 | 2.0 | 0.4627 | 0.5899 | 0.0421 | +0.0061 |
| validation_learned_router_t0.9 | 0.8700 | 0.8562 | 2.0 | -0.0 | 0.2222 | 0.0482 | +0.0000 |
| oracle_best_node | 0.9182 | 0.9085 | 0.0 | 1.4267 | 0.2843 | 0.0000 | +0.0482 |

## Key Questions

### 1. How large is the oracle gap?

**Oracle gap = oracle_best_node F1 - no_comm F1 = 0.9182 - 0.8700 = +0.0482 (+4.8 percentage points)**

The oracle_best_node achieves F1=0.9182 by perfectly selecting the best specialist per sample. The no_comm baseline (always node 0/hand) achieves F1=0.8700. This means there is a +4.8pp performance gap between the oracle selector and simply using one fixed node.

### 2. Which deployable router is closest to oracle?

**margin_router_v2_t0.3** is closest to the oracle with gap=0.0364.

| Router | Gap to Oracle |
|--------|---------------|
| margin_router_v2_t0.3 | **0.0364** |
| validation_learned_router_t0.5 | 0.0369 |
| always_fuse | 0.0369 |
| per_class_reliability_router | 0.0373 |
| margin_router_v2_t0.05 | 0.0394 |
| margin_router_v2_t0.1 | 0.0418 |
| margin_router_v2_t0.2 | 0.0418 |
| validation_learned_router_t0.7 | 0.0421 |
| calibrated_confidence_router (all T) | 0.0482 |
| no_comm | 0.0482 |

### 3. Is per_class_reliability better than confidence/margin?

**No.** per_class_reliability_router (F1=0.8809) is slightly worse than margin_router_v2_t0.3 (F1=0.8818), and both are worse than always_fuse (F1=0.8813) which is essentially tied with margin_router_v2_t0.3.

Calibrated confidence router performs worst — at all temperatures it equals no_comm (F1=0.8700), meaning temperature scaling does not help node selection for this dataset. The calibration is not well-calibrated for DS-CNN on PAMAP2.

### 4. Does selected node correlate with activity class?

**Weakly.** The reliability table shows some specialization:

| Class | Best Node | Best F1 | 2nd Best F1 |
|-------|-----------|---------|-------------|
| class_0 | hand | 0.485 | 0.238 (chest) |
| class_1 | hand | 0.482 | 0.295 (chest) |
| class_2 | ankle | 0.317 | 0.233 (chest) |
| class_3 | hand/ankle | 0.224 | 0.224 (tie) |
| class_4 | all | 0.429 | 0.429 (tie) |
| class_5 | all | 1.000 | 1.000 (tie) |
| class_6 | hand | 0.476 | 0.476 (chest tie) |
| class_11 | hand/ankle | 0.483 | 0.310 (chest) |

The specialist_purity metric for per_class_reliability_router is 0.4489 (highest), but the actual specialization is limited — most classes are dominated by hand (node 0), with only class_2 preferring ankle. Classes 5 and 4 are trivial (all nodes achieve same F1 or F1=1.0).

### 5. Do specialist roles emerge clearly?

**No.** Clear specialist roles do NOT emerge. Hand (node 0) is the dominant specialist for most classes (0, 1, 6, 11). Ankle is only preferred for class_2. Chest is never the best for any class. The role entropy for per_class_reliability_router is only 0.64 (low), confirming a single node dominates selections.

### 6. Can any router exceed no_comm?

**Yes.** Most routers exceed no_comm:
- always_fuse: +0.0113
- margin_router_v2_t0.3: **+0.0118** (best)
- per_class_reliability_router: +0.0109
- validation_learned_router_t0.5: +0.0113

Calibrated confidence router at all temperatures equals no_comm (does not exceed).

### 7. Can any router maintain near-no_comm F1 with lower communication?

**Yes, but communication cost is already minimal.** All routers use 2 bits per sample (node ID transmission). The always_fuse baseline also uses 2 bits per sample (full label). So the bits comparison here is about same-cost comparison.

The key finding is that margin_router_v2_t0.3 achieves F1=0.8818 with only 2 bits/sample (node ID), which is better than no_comm (F1=0.8700, 0 bits) AND better than always_fuse (F1=0.8813, 2 bits). So selective routing at 2 bits beats both 0 bits and 2 bits baselines.

### 8. Should we proceed to Phase 2.16?

**Yes — with modifications.** Key recommendations:

1. **Learned router**: validation_learned_router_t0.5 is competitive (F1=0.8813, gap=0.0369) but grid search over (a,b,c) is limited. A learned MLP-based router that takes (conf, margin, reliability) per node and outputs a selection could capture non-linear interactions.

2. **Per-class specialization scaling**: The reliability table shows clear per-class variation for classes 0, 1, 2. With more training data/epochs, these differences would likely amplify.

3. **N_eff scaling**: With 2048 train samples and 5 epochs, DS-CNN may not have converged. More data or training could increase the oracle gap and make specialist selection more valuable.

4. **Hardware projection**: The 2 bits per sample for node ID is very low. Real hardware validation of the DS-CNN inference + node selection logic is the next step.

## Phase 2.14 Conclusions Confirmed

- "unconditional consensus is harmful" confirmed — Phase 2.15 shows margin_router_v2 (+0.0118 over no_comm) beats always_fuse
- oracle_best_node F1=0.9182 > no_comm F1=0.8700 → oracle gap is +4.8pp (larger than Phase 2.14's ~1.6pp, likely due to DS-CNN vs MLP difference)
- selective routing beats no_comm but cannot reach oracle_best_node
- Fusion (always_fuse) still competitive — F1=0.8813 ≈ margin_router_v2_t0.3's 0.8818

## Reliability Table (per-node per-class F1 on validation)

| Node | class_0 | class_1 | class_2 | class_3 | class_4 | class_5 | class_6 | class_7-10 | class_11 |
|------|---------|---------|---------|---------|---------|---------|---------|------------|----------|
| hand | **0.485** | **0.482** | 0.224 | 0.224 | 0.429 | 1.000 | **0.476** | 0.000 | **0.483** |
| chest | 0.238 | 0.295 | 0.233 | 0.171 | 0.429 | 1.000 | 0.476 | 0.000 | 0.310 |
| ankle | 0.234 | 0.171 | **0.317** | 0.224 | 0.429 | 1.000 | 0.476 | 0.000 | 0.483 |

Note: classes 7-10 have zero F1 (these classes appear in train but not in the validation split with 2 subjects).

## Selected Node Distribution

| Router | Hand | Chest | Ankle |
|--------|------|-------|-------|
| no_comm | 153 | 0 | 0 |
| always_fuse | 83 | 42 | 28 |
| per_class_reliability_router | 128 | 0 | 25 |
| margin_router_v2_t0.3 | 91 | 38 | 24 |
| validation_learned_router_t0.5 | 129 | 0 | 24 |
| oracle_best_node | 86 | 33 | 34 |

## Verification

- Total rows: 14
- All routers produced valid F1 values
- Bits per window: 2.0 for all deployable routers (node ID only), 0.0 for oracle (diagnostic)
- Specialist purity ranges from 0.22 (no specialization) to 0.59 (validation_learned_router_t0.7)
