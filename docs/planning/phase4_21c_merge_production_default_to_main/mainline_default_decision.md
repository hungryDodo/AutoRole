# Phase 4.21C Mainline Default Decision

## Decision

`nas_cnn1d_32_2_5_int8` is approved as the production default model.

## Evidence

| Model | F1 | invoke_us | std | arena |
|---|---:|---:|---:|---:|
| CNN1D_SMALL_PAMAP2_INT8_TF215 | 0.5145 | 21,382 | n/a | 64KB |
| nas_cnn1d_32_2_5_int8 | 0.6336 | 23,797.7 | 1.313 | 64KB |

## Claim boundary

Allowed:
- NAS candidate is mainline production default.
- Board latency for this default is paper-ready candidate evidence.
- ESP-NOW interval/payload evidence remains paper-ready candidate evidence.

Not allowed:
- no energy saving claim
- no CW-Gossip board claim
- no UDP/BLE comparison claim
