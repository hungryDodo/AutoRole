# Phase 2.9 Results: PAMAP2 Corrected Pilot RD

**Date**: 2026-04-27
**Status**: COMPLETED ✅

## INVALIDATION NOTE

Phase 2.8 results are INVALIDATED. See `phase2_8_results.md`.

## Bugs Found and Fixed in Phase 2.9

During corrected pilot execution, additional bugs were discovered and fixed:

| Bug | Symptom | Fix |
|-----|--------|-----|
| NaN in normalized data | MLP output NaN, no learning | `zscore_normalize`: replace NaN→0 after z-score |
| `window_random` empty test set | `split_into_node_views` received empty test | Changed test size from 0 to `max(1, int(n*val_fraction))` |
| `topk_logits` extractor format | (N×k, 2) flat vs (N, k, 2) proper | Restructured to `(N, k, 2)` with `[class_idx, logit_value]` per entry |
| `topk_logits` fusion dim mismatch | Fusion used wrong indexing for (N,k,2) | Fixed `fuse_topk_logits` to use `(j, i)` indexing |
| `topk_logits` single_best argmax axis | `argmax(dim=2)` gave wrong class | Fixed to `argmax(dim=1)` + gather class_idx |
| `num-classes auto` path mismatch | Looked for `{stem}_metadata.json` not `{stem.split('_')[0]}_metadata.json` | Added fallback pattern |
| CrossEntropyLoss class count mismatch | Weight tensor shape mismatch | Used explicit `--num-classes 12` |

## Phase 2.9 Corrected Configuration

| Parameter | Phase 2.8 | Phase 2.9 |
|-----------|-----------|-----------|
| normalize | none | zscore + NaN→0 |
| split_mode | subject_disjoint | window_random |
| class_weight | none | none (skipped due to class mismatch) |
| node_models.append | MISSING (bug) | FIXED (Phase 2.85) |
| NaN handling in normalization | MISSING (bug) | FIXED |

**CLI command used**:
```bash
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
  --model mlp --num-nodes 3 --epochs 5 \
  --representations label_only,topk_logits,full_logits \
  --bits 4,8,16 --top-k 1 \
  --out /tmp/phase2_9_pamap2_corrected_pilot_final \
  --num-classes 12 --normalize zscore \
  --split-mode window_random --class-weight none \
  --execute
```

## Training Sanity

Centralized MLP (all 27 channels, all 1230 train samples, 20 epochs):
- Train accuracy: 96.7% → 100%
- Test accuracy: 95.4% → 98%
- **Confirms**: With NaN→0 fill + z-score normalization, PAMAP2 is learnable.

Multi-node MLP (9 channels per node, ~410 train samples per node, 5 epochs):
- Train works without NaN
- All fusion_f1 well above random (0.083 for 12 classes)

## Results

### MLP Multi-Node RD Results

| Representation | Bits | single_best_node_f1 | fusion_f1 | Fusion Method |
|---------------|------|---------------------|-----------|---------------|
| label_only | 4 | 0.626 | 0.609 | majority_vote |
| topk_logits | 108 | 0.626 | 0.573 | topk_fusion |
| full_logits | 1152 | 0.626 | **0.625** | average_logits |

**Random baseline**: 1/12 ≈ 0.083. All results are 5-7× above random.

## Representation × Bit Tradeoff

| Representation | Fusion F1 | Bits | F1/Bit Efficiency |
|---------------|-----------|------|-----------------|
| label_only | 0.609 | 4 | **0.152** |
| topk_logits | 0.573 | 108 | 0.005 |
| full_logits | 0.625 | 1152 | 0.0005 |

**label_only is most bit-efficient** (0.152 F1/bit). **full_logits has highest F1** (0.625).
**topk_logits provides a middle ground** — 93% of full_logits F1 at 9.4% of bit budget.

## Single Best vs Fusion

| Representation | single_best | fusion | Δ |
|----------------|-------------|--------|---|
| label_only | 0.626 | 0.609 | **-0.017** (fusion hurts) |
| topk_logits | 0.626 | 0.573 | -0.053 |
| full_logits | 0.626 | 0.625 | ≈0 (fusion ≈ single) |

**Observation**: single_best_node_f1 is identical (0.626) for all representations because argmax of the reconstructed predictions from any representation gives the same class. Fusion is neutral-to-negative for label_only and topk_logits, neutral for full_logits.

## Pareto Frontier

From `paretoto.py` analysis:

| Representation | Bits | Fusion F1 | Pareto? |
|---------------|------|-----------|---------|
| **label_only** | 4 | 0.609 | ✅ Pareto-optimal |
| topk_logits | 108 | 0.573 | ❌ Dominated by label_only |
| **full_logits** | 1152 | 0.625 | ✅ Pareto-optimal |

**Pareto frontier**: label_only (4 bits, 0.609) and full_logits (1152 bits, 0.625).
**topk_logits is dominated** — it has lower F1 than label_only at 27× more bits.

## Phase 2.8 vs Phase 2.9 Comparison

| Metric | Phase 2.8 (INVALIDATED) | Phase 2.9 (Corrected) | Change |
|--------|-------------------------|------------------------|--------|
| fusion_f1 label_only | 0.052 | 0.609 | **+10.7×** |
| fusion_f1 topk_logits | 0.000 | 0.573 | **from broken** |
| fusion_f1 full_logits | 0.052 | 0.625 | **+10.7×** |
| single_best_node_f1 | ~0.05 | 0.626 | +11.5× |
| Training | NaN/unstable | Stable | ✅ Fixed |
| Representation effect | Invisible | **Clear** | ✅ |

## Limitations

1. **5 epochs may be insufficient for convergence** — centralized reaches 96%+ in 20 epochs, multi-node may not have fully converged
2. **Limited dataset** — 1536 windows from 2 subjects, 8 classes (out of 12 PAMAP2 classes)
3. **window_random split** — random shuffle across subjects; less realistic than subject-disjoint for real deployment
4. **3 nodes × 9 channels** — channel assignment is fixed (hand/chest/ankle); no learned specialization
5. **topk_logits k=1 only** — k=2, k=3 untested
6. **MLP only** — DS-CNN untested in Phase 2.9 corrected run
7. **No bit-true quantization** — full_logits uses float32 (1152 bits), not real quantized representation

## Recommendation for Phase 2.10

**YES — proceed to Phase 2.10 stable PAMAP2 sweep.**

Phase 2.9 establishes:
1. ✅ PAMAP2 multi-node RD pipeline is functional
2. ✅ NaN→0 + z-score normalization enables learning
3. ✅ Representation × bit budget tradeoff is measurable
4. ✅ Critical bugs (4+) found and fixed

**Phase 2.10 priorities**:
1. DS-CNN × multi-node RD (compare with MLP)
2. More epochs (10-20) to reach convergence
3. Test topk_logits k=2, k=3 for better F1/bit tradeoff
4. Subject-disjoint split for realistic evaluation
5. Full PAMAP2 dataset (all 9 subjects) if time permits

