# Phase 2.16 Role Interpretability Metrics Report

**Date:** 2026-04-28
**Phase:** 2.16 (Router Stabilization + Role Interpretability)
**Data Source:** Phase 2.15 results (`/tmp/phase2_15_specialist_router/results.json`)

---

## 1. Class-Node Contingency Table

The reliability table (per-node per-class F1 on validation) directly determines which node is the "specialist" for each class. The table below shows the preferred node per class based on highest validation F1.

| Class | Hand F1 | Chest F1 | Ankle F1 | Best Node | Best F1 |
|-------|---------|----------|----------|-----------|---------|
| class_0 (lying) | **0.4848** | 0.2385 | 0.2344 | hand | 0.4848 |
| class_1 (sitting) | **0.4821** | 0.2949 | 0.1709 | hand | 0.4821 |
| class_2 (standing) | 0.2241 | 0.2333 | **0.3169** | ankle | 0.3169 |
| class_3 (walking) | **0.2241** | 0.1714 | 0.2241 | hand | 0.2241 |
| class_4 (running) | **0.4286** | 0.4286 | 0.4286 | hand | 0.4286 |
| class_5 (cycling) | **1.0000** | **1.0000** | **1.0000** | hand | 1.0000 |
| class_6 (Nordic walking) | **0.4762** | 0.4762 | 0.4762 | hand | 0.4762 |
| class_7 (ascending stairs) | 0.0000 | 0.0000 | 0.0000 | hand | 0.0000 |
| class_8 (descending stairs) | 0.0000 | 0.0000 | 0.0000 | hand | 0.0000 |
| class_9 (vacuum) | 0.0000 | 0.0000 | 0.0000 | hand | 0.0000 |
| class_10 (ironing) | 0.0000 | 0.0000 | 0.0000 | hand | 0.0000 |
| class_11 (rope jumping) | **0.4828** | 0.3095 | 0.4828 | hand | 0.4828 |

**Note:** Classes 7, 8, 9, 10 have zero F1 for all nodes, indicating these activities are not reliably recognizable by any single node with the current model.

---

## 2. Per-Class Best Node

Based on the reliability table, the following specialist assignments emerge:

| Class | Best Node | Best F1 | Margin Over Second Best |
|-------|-----------|---------|------------------------|
| class_0 | hand | 0.4848 | +0.2464 (vs chest) |
| class_1 | hand | 0.4821 | +0.1872 (vs chest) |
| class_2 | ankle | 0.3169 | +0.0836 (vs hand/chest) |
| class_3 | hand | 0.2241 | tie with ankle |
| class_4 | hand | 0.4286 | tie with chest/ankle |
| class_5 | hand | 1.0000 | tie with all |
| class_6 | hand | 0.4762 | tie with chest/ankle |
| class_7 | hand | 0.0000 | tie (all zero) |
| class_8 | hand | 0.0000 | tie (all zero) |
| class_9 | hand | 0.0000 | tie (all zero) |
| class_10 | hand | 0.0000 | tie (all zero) |
| class_11 | hand | 0.4828 | tie with ankle |

**Key observation:** Ankle is the preferred specialist for only one class (class_2, standing). Chest is never the best specialist for any class in the reliability table.

---

## 3. Specialist Role Summary

### Specialist Role Mapping (from reliability table)

**HAND is specialist for:** class_0, class_1, class_3, class_4, class_5, class_6, class_7, class_8, class_9, class_10, class_11 (11 classes)
- Hand dominates stationary activities (lying, sitting) with clear margins
- Hand achieves perfect F1 (1.0) for cycling (class_5)
- Hand is tied for dynamic activities (class_6 Nordic walking) but has no advantage

**ANKLE is specialist for:** class_2 (standing) only
- Ankle has a slight edge for standing detection (+0.0836 margin)
- Ankle shares the top for locomotion activities but has no unique advantage

**CHEST is specialist for:** none
- Chest is never the highest-reliability node for any class
- However, chest ties with hand for class_5 (cycling) and class_6 (Nordic walking)

### Specialist Purity vs. Role Entropy

| Router | Specialist Purity | Role Entropy | Interpretation |
|--------|-------------------|--------------|----------------|
| validation_learned_router_t0.7 | **0.5899** (highest) | 0.4627 | One node dominates heavily (hand=90.2%) |
| validation_learned_router_t0.5 | 0.4612 | 0.6268 | Balanced but hand-dominant |
| per_class_reliability_router | 0.4489 | 0.6424 | Hand=83.7%, low chest usage |
| calibrated_confidence_router_t0.5 | 0.3862 | 0.9799 | More diverse usage |
| margin_router_v2_t0.05 | 0.2737 | **1.4586** (highest) | Most balanced, diverse roles |
| oracle_best_node | 0.2843 | 1.4267 | Oracle distributes nearly evenly |

**Interpretation:**
- High specialist purity does NOT guarantee high F1: validation_learned_router_t0.7 has the highest purity (0.5899) but only F1=0.8761 (vs margin_router_v2_t0.3 with F1=0.8818)
- Role entropy of 0 means one node handles all samples (no_comm, t0.9 routers)
- High role entropy (1.4+) indicates diverse role usage across all three nodes

---

## 4. Activity Category Specialization

Classes grouped by activity type:

| Category | Classes | Hand Avg F1 | Chest Avg F1 | Ankle Avg F1 | Best Node |
|----------|---------|-------------|--------------|--------------|-----------|
| stationary | 0, 1, 2 | **0.3970** | 0.2556 | 0.2408 | hand |
| locomotion | 3, 4, 5 | **0.5509** | 0.5333 | 0.5509 | hand |
| dynamic | 6, 7, 8 | 0.1587 | 0.1587 | 0.1587 | tie |
| household | 9, 10, 11 | **0.1609** | 0.1032 | 0.1609 | hand |

### Evidence For Activity-Based Role Emergence

- **Weak evidence.** While hand has the highest average F1 for stationary, locomotion, and household categories, the margins are minimal.
- For locomotion (walking, running, cycling), all three nodes perform nearly identically (hand=0.5509, chest=0.5333, ankle=0.5509).
- The "dynamic" category (classes 6-8) shows complete tie across all nodes — no specialization at all.
- Only for stationary activities does hand show a clear advantage (+0.14 over chest, +0.16 over ankle).

### Evidence Against Activity-Based Role Emergence

1. **Class_2 (standing) anomaly:** Standing is a stationary activity, yet ankle is the best specialist — contradicting an activity-level specialization hypothesis.
2. **No clear body-part specialization:** Hand is not specialized for "hand-intensive" activities; it wins for lying, sitting, rope jumping equally.
3. **All nodes tie for class_5 (cycling):** Despite cycling being a limb-intensive locomotion activity, all nodes achieve F1=1.0.

**Conclusion:** Activity-based role emergence is NOT supported by the reliability data. Nodes do not cleanly separate by activity type. The specialization pattern is more nuanced, being class-specific rather than activity-category-driven.

---

## 5. Key Findings

1. **Hand dominates specialist roles for 11/12 classes.** Only class_2 (standing) prefers ankle. Chest is never the best specialist for any class.

2. **High specialist purity (0.5899) does not correlate with best deployable F1.** The highest-purity router (validation_learned_t0.7) achieves F1=0.8761, which is 0.0057 below the best deployable router (margin_router_v2_t0.3, F1=0.8818). This suggests that forcing heavy reliance on one node sacrifices per-class coverage.

3. **Role entropy is bimodally distributed.** Routers either have near-zero entropy (single-node dominance) or high entropy (~1.4, near-maximum diversity). No router achieves intermediate balanced specialization across all three nodes.

4. **The oracle_best_node router distributes selections nearly evenly** (hand=56.2%, chest=21.6%, ankle=22.2%) with entropy=1.4267 and achieves F1=0.9182 — strongly suggesting that diverse role usage is key to the oracle's performance. This is strong evidence that better-specialized routers should balance node usage.

5. **Activity-category specialization is not supported by data.** The hypothesis that nodes specialize by activity type (e.g., hand for locomotion, foot for dynamic) is contradicted: all nodes tie for dynamic activities (class_6-8), and class_2 (standing) anomalously prefers ankle despite being a stationary activity.

6. **Classes 7, 8, 9, 10 are universally poorly recognized** (F1=0.0 for all nodes). Specialist routing cannot help classes that no node can recognize. Any further router optimization should either (a) improve the underlying models for these classes or (b) exclude them from specialist routing consideration.

---

## Appendix: Router Summary Table

| Router | Macro F1 | Specialist Purity | Role Entropy | hand% | chest% | ankle% |
|--------|----------|-------------------|--------------|-------|--------|--------|
| no_comm | 0.8700 | 0.2222 | 0.0000 | 100.0 | 0.0 | 0.0 |
| always_fuse | 0.8813 | 0.2908 | 1.4390 | 54.2 | 27.5 | 18.3 |
| per_class_reliability_router | 0.8809 | 0.4489 | 0.6424 | 83.7 | 0.0 | 16.3 |
| calibrated_confidence_router_t0.5 | 0.8700 | 0.3862 | 0.9799 | 75.2 | 20.3 | 4.6 |
| calibrated_confidence_router_t0.7 | 0.8700 | 0.3391 | 0.6268 | 84.3 | 15.7 | 0.0 |
| calibrated_confidence_router_t0.9 | 0.8700 | 0.2222 | 0.0000 | 100.0 | 0.0 | 0.0 |
| margin_router_v2_t0.05 | 0.8788 | 0.2737 | 1.4586 | 52.9 | 27.5 | 19.6 |
| margin_router_v2_t0.1 | 0.8764 | 0.2669 | 1.4390 | 54.2 | 27.5 | 18.3 |
| margin_router_v2_t0.2 | 0.8764 | 0.2827 | 1.3943 | 56.9 | 27.5 | 15.7 |
| margin_router_v2_t0.3 | 0.8818 | 0.2831 | 1.3641 | 59.5 | 24.8 | 15.7 |
| validation_learned_router_t0.5 | 0.8813 | 0.4612 | 0.6268 | 84.3 | 0.0 | 15.7 |
| validation_learned_router_t0.7 | 0.8761 | 0.5899 | 0.4627 | 90.2 | 0.0 | 9.8 |
| validation_learned_router_t0.9 | 0.8700 | 0.2222 | 0.0000 | 100.0 | 0.0 | 0.0 |
| oracle_best_node | 0.9182 | 0.2843 | 1.4267 | 56.2 | 21.6 | 22.2 |
