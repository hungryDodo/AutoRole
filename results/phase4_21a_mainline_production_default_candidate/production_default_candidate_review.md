# Phase 4.21A Production Default Candidate Review

## Recommendation

Prepare `nas_cnn1d_32_2_5_int8` as the production default candidate.

## Evidence

| Model | F1 | invoke_us | Std | Arena |
|---|---:|---:|---:|---:|
| CNN1D_SMALL_PAMAP2_INT8_TF215 | 0.5145 | 21,382 | n/a | 64KB |
| nas_cnn1d_32_2_5_int8 | 0.6336 | 23,797.659 | 1.313 | 64KB |

## Decision Boundary

This branch prepares a mainline-ready default candidate. It does not push directly to main.

Not claimed:
- energy savings
- CW-Gossip board execution
- UDP/BLE comparison
