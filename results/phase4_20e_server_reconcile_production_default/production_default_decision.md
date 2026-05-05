# Phase 4.20E Production Default Decision

## Decision
Recommend switching production default from `CNN1D_SMALL_PAMAP2_INT8_TF215` to `nas_cnn1d_32_2_5_int8`, pending human review.

## Evidence

| Model | Server F1 | Board invoke_us | Latency ratio | Arena | Decision |
|---|---:|---:|---:|---:|---|
| CNN1D_SMALL_PAMAP2_INT8_TF215 | 0.5145 | 21,382 | 1.000 | 64KB | previous default |
| nas_cnn1d_32_2_5_int8 | 0.6336 | ~23,800 | 1.113 | 64KB | recommended default candidate |

## Rationale
NAS candidate improves server F1 by approximately +23% relative while adding only ~11% latency (+2,418us) and preserving 64KB arena usage.

## Decision Criteria Check
- [x] Higher F1 than baseline: 0.6336 > 0.5145
- [x] invoke_us <= 1.25 × baseline: 23,800 <= 26,728 (1.113 ratio)
- [x] Same arena 64KB
- [x] Valid board invoke evidence (44 samples, std=1.3us)

## Claim Boundary
- Production-default recommendation only — NOT merged default until human review
- Energy and CW-Gossip board claims are NOT ready
- CW-Gossip board: MISSING, not firmware-integrated
- Energy measurement: MISSING, no power meter available
