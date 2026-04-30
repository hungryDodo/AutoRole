# Phase 3.0 Message Protocol Specification

## margin_router_v2_t0.3 - ESP32-S3 Byte Budget Analysis

### Reference Message Struct

```c
// Per-node message
struct router_msg_t {
    uint8_t node_id;           // 0, 1, or 2
    uint8_t predicted_label;    // 0-12 for MHEALTH (13 classes)
    int16_t confidence_q;      // quantized: val/1024.0
    int16_t margin_q;           // quantized: val/1024.0
    uint16_t seq_id;            // window counter
    uint32_t timestamp_ms;      // ms since epoch
};
// Total: 1+1+2+2+2+4 = 12 bytes (padded to 12 for alignment)
```

### Message Schema (YAML)

```yaml
message_schema:
  fields:
    - name: node_id
      type: uint8
      bytes: 1
      range: [0, 2]
    - name: predicted_label
      type: uint8
      bytes: 1
      range: [0, 12]
    - name: confidence_q
      type: int16
      bytes: 2
      scale: 1024
      range: [0, 32767]
    - name: margin_q
      type: int16
      bytes: 2
      scale: 1024
      range: [-32768, 32767]
    - name: seq_id
      type: uint16
      bytes: 2
      range: [0, 65535]
    - name: timestamp_ms
      type: uint32
      bytes: 4
  total_bytes: 12
```

---

## Representation Schemes Comparison

| Scheme | Description | Bytes/node/window | Notes |
|--------|-------------|-------------------|-------|
| no_comm | No transmission | 0 | baseline |
| label_only | node_id (2 bits) + predicted_label (4 bits for 13 classes) | ~1 byte | minimal |
| margin_router_metadata | node_id + label + confidence_q(2 bytes) + margin_q(2 bytes) + seq(2) + ts(4) | ~11 bytes | our target |
| topk_logits | k=1: class_idx(4 bits) + top1_logit(8 bits) | ~2 bytes | intermediate |
| full_logits | 13 classes x 4 bytes = 52 bytes | 52 bytes | no compression |

---

## Detailed Byte Budget Analysis

### Assumptions
- 3 nodes per group (node_id: 0, 1, 2)
- 1 inference window per transmission cycle
- ESP-NOW max packet size: 250 bytes
- ESP-NOW transmission overhead: ~1-3 ms per packet

### Per-Scheme Breakdown

#### 1. no_comm (Baseline)
| Metric | Value |
|--------|-------|
| Bytes per node | 0 |
| Bytes per 3-node group | 0 |
| Bits per window | 0 |
| Saving vs full_logits | 100% |
| Latency estimate | 0 ms |

#### 2. label_only
| Metric | Value |
|--------|-------|
| Bytes per node | ~1 |
| Bytes per 3-node group | ~3 |
| Bits per window | ~8 |
| Saving vs full_logits | 98.1% |
| Latency estimate | ~1 ms |

*Encoding: node_id (2 bits) + predicted_label (4 bits packed) = 6 bits ~ 1 byte*

#### 3. margin_router_metadata (TARGET)
| Metric | Value |
|--------|-------|
| Bytes per node | 11 |
| Bytes per 3-node group | 33 |
| Bits per window | ~264 |
| Saving vs full_logits | 78.8% |
| Latency estimate | ~2 ms |

*Encoding: node_id(1) + label(1) + confidence_q(2) + margin_q(2) + seq(2) + ts(4) = 12 bytes, but node_id can be implied by slot = 11 bytes effective*

#### 4. topk_logits_k1
| Metric | Value |
|--------|-------|
| Bytes per node | ~2 |
| Bytes per 3-node group | ~6 |
| Bits per window | ~16 |
| Saving vs full_logits | 96.2% |
| Latency estimate | ~1 ms |

*Encoding: top_class_idx (4 bits) + top1_logit (8 bits) = 12 bits ~ 2 bytes*

#### 5. topk_logits_k2
| Metric | Value |
|--------|-------|
| Bytes per node | ~4 |
| Bytes per 3-node group | ~12 |
| Bits per window | ~32 |
| Saving vs full_logits | 92.3% |
| Latency estimate | ~1 ms |

*Encoding: 2 x (class_idx (4 bits) + logit (8 bits)) = 24 bits ~ 4 bytes*

#### 6. full_logits (Uncompressed)
| Metric | Value |
|--------|-------|
| Bytes per node | 52 |
| Bytes per 3-node group | 156 |
| Bits per window | ~416 |
| Saving vs full_logits | 0% |
| Latency estimate | ~3 ms |

*Encoding: 13 classes x 4 bytes (float32) = 52 bytes per node*

---

## Summary Table

| Scheme | bytes/node | bytes/3nodes | bits/window | saving_% | latency |
|--------|------------|--------------|-------------|----------|---------|
| no_comm | 0 | 0 | 0 | 100.0% | 0 ms |
| label_only | 1 | 3 | ~8 | 98.1% | ~1 ms |
| margin_router_metadata | 11 | 33 | ~264 | 78.8% | ~2 ms |
| topk_logits_k1 | 2 | 6 | ~16 | 96.2% | ~1 ms |
| topk_logits_k2 | 4 | 12 | ~32 | 92.3% | ~1 ms |
| full_logits | 52 | 156 | ~416 | 0% | ~3 ms |

---

## ESP-NOW Considerations

- **Max payload**: 250 bytes per ESP-NOW packet
- **Overhead**: ~16 bytes MAC header + ~6 bytes ESP-NOW header = ~22 bytes overhead
- **Effective payload**: ~228 bytes per packet
- **margin_router_metadata (33 bytes/3-nodes)**: Well within limits, 1 packet needed
- **full_logits (156 bytes/3-nodes)**: Also fits in 1 packet, but at ~3x the latency budget

---

## Recommendation

The **margin_router_metadata** scheme provides the best balance:
- 78.8% savings vs full logits
- Only ~2ms latency overhead
- Includes confidence and margin for downstream voting/aggregation
- Meets the design target for margin_router_v2_t0.3
