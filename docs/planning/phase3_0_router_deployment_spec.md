# Phase 3.0 Router Deployment Specification

## Router: margin_router_v2_t0.3

### Overview
- **Router Name**: margin_router_v2_t0.3
- **Target MCU**: ESP32-S3
- **Fixed-Point Quantization**: int16, scale=1024
- **Threshold**: 0.3 (Q-fixed: 307)
- **Source**: Phase 2.18f (best cross-dataset router)

## Algorithm Pseudocode

```
margin_router_v2(node_logits, threshold=0.3):
    # node_logits: List[(N, num_classes)] per-node softmax logits
    # Returns: (selected_node_per_sample, predictions)

    FOR each node n in nodes:
        # Local inference produces softmax logits
        probs = softmax(logits[n])  # shape: (N, num_classes)

        # Compute margin: max_prob - second_max_prob
        max_prob = max(probs)
        second_max_prob = max(probs excluding argmax)
        margin[n] = max_prob - second_max_prob

        # Confidence is max_prob
        confidence[n] = max_prob

    # Router collects metadata from all nodes:
    # msg[node_id] = { node_id, predicted_label, confidence_q, margin_q, seq_id, timestamp }

    # Node selection:
    best_margin_node = argmax over nodes of margin
    best_margin = margin[best_margin_node]

    IF best_margin >= threshold:
        selected_node = best_margin_node
    ELSE:
        # Fallback: use highest confidence
        selected_node = argmax over nodes of confidence

    prediction = argmax(logits[selected_node])

    RETURN selected_node, prediction
```

## Fixed-Point Representation

| Variable | Type | Scale | Notes |
|----------|------|-------|-------|
| margin_q | int16 | 1024 | margin * scale |
| confidence_q | int16 | 1024 | confidence * scale |
| threshold_q | int16 | 1024 | threshold * scale = 0.3 * 1024 = 307 |
| max_prob | int16 | 1024 | from softmax (already [0,1]) |

### Quantization Formula
```
margin_q  = (int16)(margin  * 1024)
conf_q    = (int16)(confidence * 1024)
threshold_q = 307  // 0.3 * 1024
```

## MCU Deployability (ESP32-S3)

### Memory Footprint
- **router_msg_t**: 12 bytes per node × 3 nodes = 36 bytes RX buffer
- **router_config_t**: 4 bytes
- **Static arrays only**: 40 bytes total RAM
- **No malloc/dynamic allocation**

### Compute Estimate per Inference Window
| Operation | Count | Notes |
|-----------|-------|-------|
| int16 comparisons | 6 | 2 per node (margin + confidence) |
| int16 additions | 3 | margin accumulation for argmax |
| argmax select | 3 | compare 3 margin values |
| Conditional branch | 1 | margin vs threshold |

### Per-Window Compute Budget
- At 50Hz sampling, 50% overlap: ~25 windows/sec
- Estimated cycles: < 500 per window
- **Total RAM**: ~40 bytes (static allocation)

## Fallback Behavior

```
IF max(margin_q all nodes) < threshold_q:
    selected_node = argmax(confidence_q all nodes)
    // Uses highest confidence as tiebreaker
```

Fallback triggers when all node margins are below threshold, indicating
low disagreement between specialists (uncertain situation).

## Message Schema

```c
struct router_msg_t {
    uint8_t  node_id;        // 0=wrist, 1=chest, 2=ankle
    uint8_t  predicted_label; // argmax of local softmax
    int16_t  confidence_q;   // max_prob * 1024
    int16_t  margin_q;       // (max - second_max) * 1024
    uint16_t seq_id;         // sequence number
    uint32_t timestamp_ms;   // arrival timestamp
};
```

## Hardware Configuration

### Node Assignments
| Node ID | Position | Channel Range |
|---------|----------|---------------|
| 0 | wrist | 15-24 |
| 1 | chest | 1-4 |
| 2 | ankle | 6-15 |

### Expected Performance
- **PAMAP2 F1**: 0.851 ± 0.032
- **MHEALTH F1**: 0.770 ± 0.014

## Files Generated
- `margin_router.h` — C header with structs and function prototype
- `margin_router.c` — C implementation (pure C, no malloc)
- `export_margin_router.py` — Python export script
- `router_config.json` — JSON metadata
- `configs/margin_router_v2_t0_3.yaml` — YAML hardware config