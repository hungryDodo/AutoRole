# Phase 2.9 Validity Analysis

## Phase 2.8 Invalidation

Phase 2.8 PAMAP2 RD results are **INVALIDATED** for algorithmic interpretation as of 2026-04-27.

**Root causes**:
1. `node_models.append(model)` was missing in `multinode.py` training loop — models were trained via backprop but never stored. When fusion evaluated representations, it used untrained random-initialized models.
2. PAMAP2 data was not z-score normalized — channel scales vary 100x (ch0 mean≈32, ch26 mean≈-44), causing gradient asymmetry and preventing effective learning.
3. NaN values (0.31% of raw data) were not handled during normalization — `np.mean/np.std` propagate NaNs, corrupting statistics.

**What Phase 2.8 IS**: A valid pipeline execution record (code ran, artifacts generated, no crashes).
**What Phase 2.8 IS NOT**: A valid source for RD tradeoff conclusions or Pareto analysis.

**Fixes applied in Phase 2.85**:
- Added `node_models.append(model)` in training loop
- Implemented train-only z-score normalization in `normalization.py`
- Used `np.nanmean/np.nanstd` for NaN-aware statistics

## Phase 2.9 Corrected vs Phase 2.8 Floor

| Representation | Phase 2.8 fusion_f1 (invalidated) | Phase 2.9 corrected fusion_f1 | Delta |
|----------------|-----------------------------------|-------------------------------|-------|
| label_only | 0.052 | PENDING | ? |
| topk_logits | 0.000 | PENDING | ? |
| full_logits | 0.052 | PENDING | ? |

**Phase 2.8 floor interpretation**: Phase 2.8 fusion_f1 values (~0.05 for 8-class = slightly below random chance of 0.125) reflect random-initialized models with no training signal. Phase 2.9 corrected results should show significantly higher fusion_f1 if the bug fixes work.

## Representation Effect

**Cannot be assessed until Phase 2.9 data is available.**

The key question is whether `label_only`, `topk_logits`, and `full_logits` produce differentiated fusion_f1 values in Phase 2.9. If they do, representation choice genuinely matters for PAMAP2 multi-node fusion. If they cluster together, it suggests either:
- Training is still insufficient to expose representation differences, or
- PAMAP2's 9-channel-per-node structure makes all representations equally hard/easy

## Single Best vs Fusion

**Cannot be assessed until Phase 2.9 data is available.**

Phase 2.8 showed `single_best_node_f1 ≈ fusion_f1 ≈ 0.05` — a floor effect. Phase 2.9 corrected results should reveal whether fusion (average_logits, majority_vote, topk_fusion) outperforms the best single node, which would validate multi-node cooperation benefit.

## Pareto Analysis

**Cannot be assessed until Phase 2.9 data is available.**

Phase 2.8 Pareto frontier was trivially label_only (4 bits, 0.052 fusion_f1) — only because all representations performed equally poorly. Phase 2.9 should reveal whether a real Pareto gap exists between 4-bit and higher-bit representations.

## Recommendation

**HOLD on Phase 2.10 stable PAMAP2 sweep until Phase 2.9 corrected pilot data is reviewed.**

If Phase 2.9 corrected fusion_f1 is significantly above Phase 2.8 floor (e.g., > 0.20), then:
- Proceed to Phase 2.10 with the corrected pipeline
- Run full bit budget sweep (2, 4, 8, 16 bits)
- Assess Pareto frontier properly

If Phase 2.9 corrected fusion_f1 remains near floor (e.g., < 0.10), the issue is scale (1 epoch + 1024 samples insufficient for PAMAP2), not bugs — and we should consider returning to UCI_HAR pseudo-node which is easier to learn, or increasing epochs/samples for PAMAP2.

## Status

**Awaiting**: `/tmp/phase2_9_pamap2_corrected_pilot/multinode_results.json`
