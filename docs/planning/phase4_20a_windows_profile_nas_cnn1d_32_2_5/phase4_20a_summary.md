# Phase 4.20A Windows NAS Board Profile

## Model
nas_cnn1d_32_2_5_int8 (NAS candidate from Phase 4.19A2)

## Board Results
- Build: PASS (1019 KB)
- Flash: PASS (COM8)
- Schema: PASS
- AllocateTensors: PASS
- invoke_us: 23,801
- arena: 65,536 (64 KB)
- heap: 236,624

## Comparison vs Baseline (CNN1D_SMALL_PAMAP2_INT8_TF215)
| Metric | Baseline | NAS |
|--------|----------|-----|
| Server F1 | 0.5145 | 0.6336 |
| Board invoke_us | 21,382 | 23,801 |
| Arena | 64 KB | 64 KB |
| Heap | 253,312 | 236,624 |

## Verdict
NAS_STRONG_CANDIDATE ¡ª latency penalty acceptable (+11%), F1 gain substantial (+23%)
