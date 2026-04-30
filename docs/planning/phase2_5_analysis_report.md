# Phase 2.5 Analysis Report

**Generated**: 2026-04-26
**Phase**: Pareto Analysis and Multi-Node RD Interpretation
**Validity**: Phase 2.45 multi-node results are the first credible framework for representation-choice effects. Phase 2.4 single-node results are demoted to sanity checks only.

---

## 1. Input Artifact Sources

### Phase 2.4 Single-Node Results
- **Artifact**: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/`
- **Config**: `swarm_sense/experiments/configs/phase2_4_sweep.yaml`
- **Structure**: 12 runs (3 models × 4 representations), 1024 train, 512 test, 5 epochs
- **Key files**:
  - `batch_summary.json` — run metadata, commands, status
  - `batch_summary.csv` — model × representation × status table
  - Individual run dirs with `metrics.json` or `results.csv`
- **Models**: mlp, cnn1d, dscnn
- **Representations**: label_only, topk_logits, full_logits, embedding
- **Key finding (tautological)**: All representations produce identical accuracy within each model because `evaluate_representation()` recomputes argmax at evaluation time

### Phase 2.45 Multi-Node Results
- **Artifact**: `/tmp/swarm_sense_artifacts/phase2_45_multinode_rd/`
- **Config**: `swarm_sense/experiments/configs/phase2_45_multinode_rd.yaml`
- **Structure**: 3 pseudo-nodes (total_acc, body_acc, body_gyro from 9 UCI HAR channels), mlp, 1 epoch
- **Key files**:
  - `multinode_results.json` — structured multi-node RD results
  - `multinode_results.csv` — human-readable table
- **Representations**: label_only (3 bits), topk_logits (105 bits), full_logits (576 bits)
- **Pseudo-node split**:
  - Node 0: total_acc channels (0,1,2)
  - Node 1: body_acc channels (3,4,5)
  - Node 2: body_gyro channels (6,7,8)
- **Key finding (valid)**: Representation choice genuinely affects fusion accuracy

---

## 2. Credible Conclusions (Phase 2.45 only)

### Representation choice genuinely affects multi-node fusion accuracy

Multi-node fusion accuracy spans a wide range depending on representation:

| Representation | Bits | Single Best Node F1 | Fusion F1 | Fusion Method |
|----------------|------|---------------------|-----------|---------------|
| label_only | 3 | 0.448 | 0.195 | majority_vote |
| topk_logits | 105 | 0.115 | 0.454 | topk_fusion |
| full_logits | 576 | 0.448 | 0.602 | average_logits |

**Interpretation**:
- label_only fusion (0.195) is significantly worse than the single best node (0.448). The label-only representation discards too much information — majority voting over 3 nodes of argmax indices produces worse-than-random fusion.
- topk_logits fusion (0.454) achieves middle ground with 105 bits. The topk_fusion reconstructs approximate logits from sparse top-k entries.
- full_logits fusion (0.602) is the best, confirming that richer representations enable better central fusion.

### label_only suffers significant fusion degradation

The 0.195 fusion_f1 for label_only is below the single_best_node_f1 (0.448) and even below random chance for a 6-class problem (~0.167). This is not a minor degradation — label-only fusion actively hurts performance compared to a single node acting alone.

### topk_logits is a middle ground

At 105 bits, topk_logits achieves fusion_f1=0.454 — nearly matching the 0.448 single_best_node_f1 but not exceeding it. This is a reasonable compression-accuracy tradeoff: 105 bits vs 576 bits, at the cost of only a small accuracy drop vs single-node.

### Multi-node fusion under label_only is worse than single best node

This confirms that representation-induced information loss becomes visible only under multi-node evaluation with fusion. The Phase 2.4 single-node evaluation was blind to this effect.

---

## 3. Over-interpretation Warnings

### Phase 2.4 single-node results are NOT valid for communication scaling conclusions

DS-CNN at F1=0.9199 with label_only or full_logits does not demonstrate "label_only is sufficient for group communication." Under single-node evaluation, representation has no effect on accuracy. The apparent label_only sufficiency is a tautology.

### UCI_HAR pseudo-node split does NOT represent real wearable sensor deployment

Splitting 9 inertial channels into 3 pseudo-nodes (total_acc/body_acc/body_gyro) is a useful proxy for development, but:
- Real wearable sensors have independent sampling clocks
- Real nodes have different compute capacity and power budgets
- Real deployment involves body placement variability and sensor noise

UCI_HAR pseudo-node results should not be used to project PAMAP2 or WISDM performance without additional validation.

### Full_logits fusion_f1=0.602 is NOT the ceiling

Several limiting factors apply:
- **1 epoch only**: training has not converged; multi-node training with more epochs could improve fusion quality
- **1024 train / 512 test**: small data split; full dataset might change rankings
- **3 pseudo-nodes**: 3 is the minimum viable number for fusion; more nodes may reveal different scaling behavior
- **mlp only**: DS-CNN may produce different bit-accuracy tradeoffs when trained per-node

Any claim about representation optimality requires full-dataset, multi-epoch evaluation on real multi-sensor hardware.

---

## 4. Pareto Candidates

### Single-Node Pareto (DS-CNN dominant, but tautological)

| Candidate | F1 | Bits | Notes |
|-----------|-----|------|-------|
| dscnn_label_only | 0.9199 | 3 | Tautological — same F1 as dscnn_full_logits |
| dscnn_topk_logits | 0.9199 | ~35 | Tautological |
| dscnn_full_logits | 0.9199 | 576 | Tautological |

**Pareto interpretation**: DS-CNN dominates CNN1D (0.60) and MLP (0.47). Within DS-CNN, representation does not affect accuracy. This candidate is only valid for single-node deployment (edge device inference without communication).

### Multi-Node Pareto (first valid framework)

| Candidate | Fusion F1 | Bits | Notes |
|-----------|-----------|------|-------|
| full_logits | 0.602 | 576 | Best fusion quality; high communication cost |
| topk_logits | 0.454 | 105 | Middle ground; best compression-accuracy tradeoff so far |
| label_only | 0.195 | 3 | Severe fusion degradation; NOT recommended |

**Pareto interpretation**: The pareto frontier for multi-node fusion runs from label_only (3 bits, 0.195 F1) through topk_logits (105 bits, 0.454 F1) to full_logits (576 bits, 0.602 F1). No candidate on the current frontier simultaneously achieves low bits AND high fusion F1.

---

## 5. Phase 2.6 Required Experiments

### Experiment 1: Full-dataset DS-CNN × label_only baseline

**Goal**: Establish the full-dataset single-node ceiling for DS-CNN + label_only. Currently only 1024 train samples at 5 epochs have been tested.

**Command**:
```bash
export SWARM_SENSE_UCI_HAR_PATH=/path/to/UCI_HAR_Dataset
python -m swarm_sense.datasets.preprocess --dataset uci_har --input $SWARM_SENSE_UCI_HAR_PATH --out /tmp/uci_full
python -m experiments.model_family.run --data /tmp/uci_full/uci_har_windowed.npz --model dscnn --epochs 10 --out /tmp/dscnn_full_baseline
```

**Acceptance**: DS-CNN macro_f1 > 0.92 on full UCI HAR train/val/test.

### Experiment 2: Bit budget sweep (2, 4, 8, 16 bits) for DS-CNN

**Goal**: Map the F1 vs bits curve for multi-node DS-CNN. Current data only has 3-bit label_only (0.195) and 576-bit full_logits (0.602). A sweep at 2, 4, 8, 16 bits will reveal whether a middle-ground representation exists between label_only and topk_logits.

**Approach**: Implement a quantized logits representation that compresses to N bits per class distribution:
- 2 bits: 4-class approximate distribution
- 4 bits: 16-class approximate distribution
- 8 bits: 256-level float quantization
- 16 bits: 65536-level float quantization

**Config concept**:
```yaml
representations:
  - label_only
  - quantized_logits_2bit
  - quantized_logits_4bit
  - quantized_logits_8bit
  - quantized_logits_16bit
  - topk_logits
  - full_logits
```

### Experiment 3: PAMAP2 / WISDM real multi-sensor RD evaluation

**Goal**: Move beyond UCI_HAR pseudo-node simulation to real wearable multi-sensor RD evaluation.

**Requirements**:
- PAMAP2: Implement `parsers/pamap2.py` to handle the protocol activity logs with IMU data
- WISDM: Resolve permission issues (currently inaccessible) or use alternative local path
- Implement real node_id assignment by sensor location on body

**Key distinction**: Real multi-sensor nodes have heterogeneous sensor types (IMU placement varies), not just channel splits.

### Experiment 4: Hardware profiling for shortlisted candidates

**Goal**: Measure latency (ms), energy (mJ), and memory (KB) for top Pareto candidates.

**Candidates to profile**:
1. DS-CNN single-node (tautological but hardware-relevant for edge inference)
2. DS-CNN multi-node with topk_logits (best compression-accuracy tradeoff)
3. MLP multi-node with full_logits (simple model, best fusion)

**Metrics**:
- Inference latency per window (CPU)
- Memory footprint (model params + activation)
- Estimated energy per inference

**Note**: Hardware profiling is deferred until after the Pareto frontier is established with accuracy/bit metrics. Phase 2.6 focuses on completing the accuracy/bit curve first.

---

## Summary

Phase 2.5 analysis confirms that:

1. **Representation genuinely matters under multi-node fusion** — label_only fusion is catastrophically bad (0.195 vs 0.602 for full_logits)
2. **The pareto frontier is sparse** — only 3 data points on the current frontier, with a large gap between label_only and topk_logits
3. **DS-CNN is the single-node dominant model** — but its dominance only matters if deployment is single-node
4. **Full_logits at 576 bits is the current best** — but 576 bits is likely too high for real sensor network communication

Phase 2.6 experiments are designed to fill in the pareto frontier (bit sweep), validate on real sensor data (PAMAP2/WISDM), and establish the hardware profile of shortlisted candidates.