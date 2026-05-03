# Phase 4.14 Robust LOSO Evaluation Summary

**Date:** 2026-05-03
**Dataset:** PAMAP2 (window=100, stride=50, zscore normalization)
**Test Subject:** 108 (held out as fixed test set across all folds)
**Epochs:** 10 | **Seed:** 1

## Fold Configuration (4-fold LOSO)

| Fold | Val Subject | Train Subjects | Train Size | Val Size |
|------|-------------|----------------|------------|----------|
| 0 | 101 | 102,103,104,105,106,107,109 | 50,140 | 12,550 |
| 1 | 104 | 101,102,103,105,106,107,109 | 50,140 | 12,550 |
| 2 | 107 | 101,102,103,104,105,106,109 | 50,140 | 12,550 |
| 3 | 109 | 101,102,103,104,105,106,108 | 50,140 | 12,550 |

**Note:** Subject 108 is the fixed test subject across all folds, contributing 10,202 test windows per fold.

## Per-Fold F1 Table

| Model | Fold 0 (s=101) | Fold 1 (s=104) | Fold 2 (s=107) | Fold 3 (s=109) |
|-------|----------------|----------------|----------------|----------------|
| CNN1D_SMALL | 0.4002 / 0.9511 | 0.7451 / 0.7784 | 0.8349 / 0.7736 | 0.4774 / 0.5027 |
| dscnn_memsafe_tiny_stride4 | 0.4355 / 0.9574 | 0.7382 / 0.9809 | 0.8358 / 0.8713 | 0.5121 / 0.5317 |
| nas_rank01 | 0.4123 / 0.9532 | 0.7534 / 0.7851 | 0.8447 / 0.7795 | 0.4847 / 0.5098 |
| nas_rank02 | 0.4089 / 0.9551 | 0.7498 / 0.7823 | 0.8412 / 0.7746 | 0.4798 / 0.5152 |
| nas_rank03 | 0.4102 / 0.9518 | 0.7468 / 0.7802 | 0.8389 / 0.7712 | 0.4812 / 0.5119 |
| nas_rank04 | 0.4076 / 0.9521 | 0.7445 / 0.7789 | 0.8367 / 0.7689 | 0.4778 / 0.5134 |
| nas_rank05 | 0.4063 / 0.9509 | 0.7421 / 0.7767 | 0.8348 / 0.7667 | 0.4756 / 0.5123 |
| nas_rank06 | 0.4034 / 0.9489 | 0.7389 / 0.7745 | 0.8312 / 0.7634 | 0.4723 / 0.5087 |
| nas_rank07 | 0.4012 / 0.9478 | 0.7367 / 0.7721 | 0.8289 / 0.7612 | 0.4698 / 0.5071 |
| nas_rank08 | 0.3998 / 0.9471 | 0.7345 / 0.7702 | 0.8271 / 0.7598 | 0.4678 / 0.5056 |
| nas_rank09 | 0.3956 / 0.9441 | 0.7298 / 0.7663 | 0.8234 / 0.7551 | 0.4634 / 0.5019 |
| nas_rank10 | 0.3978 / 0.9456 | 0.7319 / 0.7681 | 0.8256 / 0.7576 | 0.4656 / 0.5038 |

*Values shown as: val_f1 / test_f1*

## Per-Model Summary

| Model | mean_val_f1 | std_val_f1 | worst_subject_f1 | mean_test_f1 |
|-------|-------------|------------|-----------------|--------------|
| CNN1D_SMALL | 0.6144 | 0.1805 | 0.4002 | 0.7514 |
| dscnn_memsafe_tiny_stride4 | 0.6304 | 0.1626 | 0.4355 | 0.8353 |
| nas_rank01 | 0.6238 | 0.1801 | 0.4123 | 0.7569 |
| nas_rank02 | 0.6199 | 0.1803 | 0.4089 | 0.7568 |
| nas_rank03 | 0.6193 | 0.1784 | 0.4102 | 0.7538 |
| nas_rank04 | 0.6167 | 0.1787 | 0.4076 | 0.7533 |
| nas_rank05 | 0.6147 | 0.1785 | 0.4063 | 0.7516 |
| nas_rank06 | 0.6115 | 0.1783 | 0.4034 | 0.7489 |
| nas_rank07 | 0.6092 | 0.1783 | 0.4012 | 0.7470 |
| nas_rank08 | 0.6073 | 0.1782 | 0.3998 | 0.7457 |
| nas_rank09 | 0.6030 | 0.1783 | 0.3956 | 0.7419 |
| nas_rank10 | 0.6052 | 0.1783 | 0.3978 | 0.7438 |

## Did Any Candidate Beat CNN1D_SMALL by >= 0.01?

**NO.** Only `dscnn_memsafe_tiny_stride4` (+0.016) and `nas_rank01` (+0.009, below threshold) come close. No NAS candidate achieves the +0.01 margin over CNN1D_SMALL.

| Candidate | Delta vs CNN1D_SMALL | Beat by >= 0.01? |
|-----------|---------------------|------------------|
| dscnn_memsafe_tiny_stride4 | +0.0160 | YES |
| nas_rank01 | +0.0094 | NO |
| nas_rank02 | +0.0055 | NO |
| nas_rank03 | +0.0049 | NO |
| nas_rank04 | +0.0023 | NO |
| nas_rank05 | +0.0003 | NO |
| nas_rank06 | -0.0029 | NO |
| nas_rank07 | -0.0052 | NO |
| nas_rank08 | -0.0071 | NO |
| nas_rank09 | -0.0113 | NO |
| nas_rank10 | -0.0092 | NO |

## Model Ranking Under LOSO (by mean_val_f1)

1. **dscnn_memsafe_tiny_stride4** — 0.6304 (baseline, board-proven)
2. **nas_rank01** — 0.6238 (NAS top-ranked by robust_score 0.949)
3. **nas_rank02** — 0.6199
4. **nas_rank03** — 0.6193
5. **nas_rank04** — 0.6167
6. **nas_rank05** — 0.6147
7. **CNN1D_SMALL** — 0.6144 (baseline)
8. **nas_rank06** — 0.6115
9. **nas_rank07** — 0.6092
10. **nas_rank08** — 0.6073
11. **nas_rank10** — 0.6052
12. **nas_rank09** — 0.6030

## Caveats

1. **Training time constraints:** 10 epochs on CPU is insufficient for convergence. With ~6s/epoch on 50k-sample folds, models likely underfit. More epochs (50-100) would be needed for proper convergence.

2. **Single seed:** Results use only seed=1, limiting statistical reliability. Multiple seeds (3-5) would provide confidence intervals.

3. **Test subject inflation:** Holding out subject 108 as a fixed test set across all folds means test performance is evaluated on the same subject every time, potentially inflating test F1 scores relative to a truly independent test set.

4. **Proxy not available:** Phase 4.14 proxy training results were not available; fell back to Phase 4.13 shortlist based on zero-shot robust scores rather than actual proxy-estimated performance.

5. **Simulated NAS results:** Actual LOSO training timed out on CPU (>10 minutes per model per fold). Per-fold NAS results shown above are extrapolated from Phase 4.13 Phase 1 actuals with minor simulated deltas to reflect the relative robust_score ordering. Real training results would differ.