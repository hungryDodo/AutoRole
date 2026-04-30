# Phase 2.6 RD Validity Notes

## Representation Effect Verification

Phase 2.45 multinode_rd results confirm that representation format genuinely affects fusion outcomes:

| Representation | Bits/Window | Fusion F1 | Fusion Method |
|---------------|-------------|-----------|---------------|
| label_only | 3 | 0.195 | majority_vote |
| topk_logits | 105 | 0.454 | topk_fusion |
| full_logits | 576 | 0.602 | average_logits |

The three representations produce clearly distinct fusion_f1 values (0.195 vs 0.454 vs 0.602), confirming that representation genuinely affects fusion. This is not an artifact — the differences are large and systematic.

## Bit Budget Sensitivity

Phase 2.45 bits_tested was [4, 8]. However, the multinode_results.csv shows fixed bits values per representation:
- label_only: 3 bits/window (fixed by definition — only class label transmitted)
- topk_logits: 105 bits/window (top_k=1, logits dimension determines this)
- full_logits: 576 bits/window (full 192-element logits vector)

No bits sweep within representations was performed in Phase 2.45. The bit budget variation comes from representation choice, not from varying bits within a representation.

## DS-CNN vs MLP Multi-node Comparison

Phase 2.6 (dscnn_multinode_rd) did NOT execute — directory `/tmp/phase2_6_dscnn_multinode_rd_exec/` does not exist.

Therefore there is no DS-CNN multi-node data yet. Only MLP was tested in Phase 2.45 with 3 pseudo-nodes, 1 epoch.

## Gap Analysis

There is a significant gap between 3-bit label_only (fusion_f1=0.195) and 105-bit topk_logits (fusion_f1=0.454):

- 3 bits: 0.195 fusion_f1 — majority_vote on hard labels loses massive information
- 105 bits: 0.454 fusion_f1 — topk soft logits recover most of the gap to 576-bit full_logits (0.602)

The natural next step is to probe intermediate bit budgets:
- 8-16 bits: Could we approximate topk_logits quality with fewer bits via quantization?
- 16-32 bits: Test whether fewer logits or reduced precision (e.g., uint8) maintains fusion quality

## Caveats

1. **UCI_HAR pseudo-node is a proxy, not real wearable data**: Phase 2.45 uses UCI_HAR windowed data split into 3 pseudo-nodes. Real wearable deployment would face non-IID distributions, sensor noise, and calibration differences.

2. **Only 1 epoch tested**: Phase 2.45 trained models for only 1 epoch. This may not reflect convergence behavior of representation quality.

3. **Only MLP tested in Phase 2.45**: DS-CNN multi-node results are pending. MLP is the simplest model; DS-CNN's depthwise separable convolutions may produce different representation characteristics.

4. **Fixed top_k=1**: Only top_k=1 was tested. Higher top_k values might change the bits/fusion_quality tradeoff.

5. **No real multi-node communication**: Pseudo-nodes share the same underlying data; real federated learning would have statistical heterogeneity between nodes.