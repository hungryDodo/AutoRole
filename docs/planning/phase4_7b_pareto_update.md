# Phase 4.7b: Pareto Frontier Update

**Date**: 2026-05-02
**Branch**: `phase4.7b-review-validation`

## Updated Pareto Table

| Rank | Model | Latency (invoke_us) | Arena | macro_f1 | accuracy | Notes |
|------|-------|---------------------|-------|----------|----------|-------|
| 1 | **CNN1D_SMALL** | 38,615 us (38.6ms) | 64 KB | 0.7563 | 0.8497 | PAMAP2 3-seed mean; latency winner |
| 2 | **dscnn_memsafe_stride4** | 85,904 us (85.9ms) | 64 KB | 0.9167 (proxy-based inference) | 0.9216 (proxy-based inference) | DSCNNBaseline proxy; NOT directly measured for memsafe_stride4 |

## Accuracy Caveat

The dscnn_memsafe_stride4 accuracy values (macro_f1=0.9167, accuracy=0.9216) are **ARCHITECTURE INFERRED from DSCNNBaseline proxy measurement**, not directly measured for the memsafe_stride4 architecture variant. Direct measurement is pending.

- **CNN1D_SMALL**: accuracy = 0.7563 macro_f1 / 0.8497 acc (PAMAP2, 3-seed mean) — **direct measurement**
- **dscnn_memsafe_stride4**: accuracy = 0.9167 macro_f1 / 0.9216 acc — **proxy-based inference from DSCNNBaseline**

## Pareto Frontier Interpretation

- **CNN1D_SMALL**: dominates on latency (38.6ms vs 85.9ms = 2.22x faster)
- **dscnn_memsafe_stride4**: potentially dominates on accuracy (+16pp macro_f1 proxy advantage), but accuracy is proxy-inferred, not measured
- The actual Pareto frontier cannot be definitively drawn until dscnn_memsafe_stride4 accuracy is directly measured
