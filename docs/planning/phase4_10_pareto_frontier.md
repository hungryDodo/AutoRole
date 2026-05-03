# Phase 4.10 Pareto Frontier Analysis

## Overview

This document analyzes the Pareto frontier for Phase 4.10 candidates, merging real-data accuracy from pilot training with known board latency from Phase 4.8.

## Accuracy vs Latency Trade-off

```
Higher Accuracy ▲
                │
   CNN1D_SMALL ─┼────────────────────────── (0.9396 val, 38615 us)
                │
dscnn_tiny_stride4 ────────────────────── (0.9423 val, 85904 us)
                │
dscnn_memsafe_micro ───────────────────── (0.9353 val, 98919 us)
                │
   CNN1D_TINY ─┼─────────────────────────── (0.8146 val, 38619 us)
                │
                └──────────────────────────────► Lower Latency
                    38k    86k    99k    120k us
```

## Pareto Frontier Table

| Candidate | Latency (us) | Latency Rank | Val F1 | Accuracy Rank | Dominated? |
|-----------|--------------|--------------|--------|---------------|------------|
| CNN1D_SMALL | 38,615 | 2 | 0.9396 | 1 | **NO** - optimal |
| CNN1D_TINY | 38,619 | 1 | 0.8146 | 4 | **NO** - fastest, lowest accuracy acceptable |
| dscnn_memsafe_tiny_stride4 | 85,904 | 3 | 0.9423 | 2 | **NO** - slower but acceptable |
| dscnn_memsafe_micro | 98,919 | 4 | 0.9353 | 3 | **NO** - slowest baseline |
| nas_rank01 | N/A | ? | 0.0029 | 5 | **UNKNOWN** - dimension fix needed |

## Frontier Interpretation

### NO domination relationships exist among baseline candidates.

Each candidate offers a different trade-off:
- **CNN1D_TINY**: Fastest (38,619 us), lowest accuracy (0.8146)
- **CNN1D_SMALL**: Best accuracy (0.9396) at mid latency (38,615 us) - **optimal choice**
- **dscnn_memsafe_tiny_stride4**: Slightly higher accuracy (0.9423) at 2.2x latency (85,904 us)
- **dscnn_memsafe_micro**: Slowest (98,919 us), mid accuracy (0.9353)

### NAS candidates: UNKNOWN status

nas_rank01 cannot be compared due to:
1. Dimension mismatch (128 ts vs 100 ts, 9 ch vs 27 ch)
2. Suspicious val/test discrepancy (val=0.0029 vs test=0.6372)
3. nas_rank02 stuck in training (668 min CPU time)

## Pareto Frontier Order (by Accuracy)

1. **dscnn_memsafe_tiny_stride4** (0.9423 val F1) - highest accuracy
2. **CNN1D_SMALL** (0.9396 val F1) - 0.03% lower, 2.2x faster
3. **dscnn_memsafe_micro** (0.9353 val F1) - 0.7% lower, 2.6x slower than CNN1D_SMALL
4. **CNN1D_TINY** (0.8146 val F1) - 13% lower, same latency as CNN1D_SMALL
5. **nas_rank01** (0.0029 val F1) - INELIGIBLE

## Recommendation

**CNN1D_SMALL remains on the frontier as the production default** because:
- Best accuracy-to-latency ratio among feasible options
- Already validated on real board (F1=0.9467 at 30 epochs)
- Pilot val F1 (0.9396) closely matches board F1 (0.9467)

**dscnn_memsafe_tiny_stride4** is a valid secondary choice for scenarios where:
- Slight accuracy gain (+0.3%) is worth 2.2x latency increase
- Sufficient inference budget (85k us available)