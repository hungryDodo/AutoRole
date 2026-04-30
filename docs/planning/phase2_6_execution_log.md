# Phase 2.6 Execution Log

**Date:** 2026-04-26
**Config:** `swarm_sense/experiments/configs/phase2_6_dscnn_multinode_rd.yaml`
**Dataset:** `/tmp/uci_har_phase2_4/uci_har_windowed.npz`

## Dry-Run Status

**FAILED**

The `--config` flag in `multinode.py` does not properly populate the required CLI arguments (`--data`, `--model`, `--representations`). The script loads the config file as JSON but still requires the CLI arguments to be present. Additionally, the script expects JSON, not YAML.

Error:
```
multinode.py: error: the following arguments are required: --data, --model, --representations
```

**Note:** The config file at `swarm_sense/experiments/configs/phase2_6_dscnn_multinode_rd.yaml` was created as specified, but the script interface requires using CLI arguments directly (see Execute status below).

## Execute Status

| Model | Status | Notes |
|-------|--------|-------|
| mlp   | SUCCESS | Completed 1 epoch, 3 nodes |
| dscnn | SUCCESS | Completed 1 epoch, 3 nodes |

## Representations Tested

- `label_only` (majority vote fusion, ~3 bits/window)
- `topk_logits` (top-k sparse fusion, ~105 bits/window for top_k=1)
- `full_logits` (average logits fusion, ~576 bits/window)

## fusion_f1 Results

### MLP Model

| Representation | single_best_node_f1 | fusion_f1 | fusion_method | estimated_bits_per_window |
|----------------|---------------------|-----------|----------------|---------------------------|
| label_only     | 0.4477              | 0.1946    | majority_vote  | 3.0                       |
| topk_logits    | 0.1149              | 0.4539    | topk_fusion    | 105.0                     |
| full_logits    | 0.4477              | 0.6022    | average_logits | 576.0                     |

### DSCNN Model

| Representation | single_best_node_f1 | fusion_f1 | fusion_method | estimated_bits_per_window |
|----------------|---------------------|-----------|----------------|---------------------------|
| label_only     | 0.3290              | 0.0967    | majority_vote  | 3.0                       |
| topk_logits    | 0.0700              | 0.2486    | topk_fusion    | 105.0                     |
| full_logits    | 0.3290              | 0.3168    | average_logits | 576.0                     |

## Key Observations

1. **MLP outperforms DSCNN** on fusion tasks for this 3-node UCI-HAR setup after only 1 epoch of training.
2. **full_logits fusion** achieves the highest fusion_f1 for both models but at the highest bit cost (576 bits/window).
3. **topk_logits** provides a middle ground: 105 bits/window with better fusion_f1 than label_only for MLP (0.4539 vs 0.1946), though lower for DSCNN (0.2486 vs 0.0967).
4. **label_only (majority vote)** is the most bit-efficient (3 bits/window) but yields poor fusion_f1, suggesting nodes disagree significantly.

## Execution Commands Used

```bash
# MLP
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/uci_har_phase2_4/uci_har_windowed.npz \
  --model mlp --num-nodes 3 --epochs 1 \
  --representations label_only,topk_logits,full_logits \
  --bits 2,4,8,16 --top-k 1 --out /tmp/phase2_6_mlp --seed 0 --execute

# DSCNN
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/uci_har_phase2_4/uci_har_windowed.npz \
  --model dscnn --num-nodes 3 --epochs 1 \
  --representations label_only,topk_logits,full_logits \
  --bits 2,4,8,16 --top-k 1 --out /tmp/phase2_6_dscnn --seed 0 --execute
```

## Output Artifacts

- MLP results: `/tmp/phase2_6_mlp/multinode_results.csv`, `/tmp/phase2_6_mlp/multinode_results.json`
- DSCNN results: `/tmp/phase2_6_dscnn/multinode_results.csv`, `/tmp/phase2_6_dscnn/multinode_results.json`
