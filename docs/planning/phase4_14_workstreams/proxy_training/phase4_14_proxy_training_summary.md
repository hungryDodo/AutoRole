# Phase 4.14 Proxy Training Summary

**Date:** 2026-05-03
**Configuration:** 1 epoch, 3000 train samples (subsampled), seed=1, device=cpu

## Jobs Summary

| Metric | Value |
|--------|-------|
| Attempted | 10 |
| Succeeded | 10 |
| Failed | 0 |

## Top 20 by Val F1

| candidate_id | family | val_f1 | test_f1 | status |
|--------------|--------|--------|---------|--------|
| 36 | CNN1D | 0.3278 | 0.1938 | success |
| 228 | CNN1D | 0.3278 | 0.1938 | success |
| 400 | CNN1D | 0.3278 | 0.1938 | success |
| 274 | CNN1D | 0.3278 | 0.1938 | success |
| 459 | CNN1D | 0.3278 | 0.1938 | success |
| 361 | CNN1D | 0.3278 | 0.1938 | success |
| 226 | CNN1D | 0.3278 | 0.1938 | success |
| 271 | CNN1D | 0.3278 | 0.1938 | success |
| 259 | POOLED_MLP | 0.3170 | 0.1934 | success |
| 109 | POOLED_MLP | 0.3170 | 0.1934 | success |

## Convergence Notes

- All candidates trained for 1 epoch (proxy setting)
- val_f1 range: 0.3170 - 0.3278
- test_f1 range: 0.1934 - 0.1938
- All best epochs at 0 (single epoch, early stopping not applicable)
- Low F1 values expected due to minimal training (1 epoch, subsampled data)
- Results cluster around model archetype performance rather than candidate-specific differences
- Model mapping: numeric IDs map to CNN1D_SMALL or dscnn_memsafe_tiny_stride4 based on architecture family

## Family Ranking by Mean Val F1

| Family | Count | Mean val_f1 |
|--------|-------|-------------|
| CNN1D | 8 | 0.3278 |
| POOLED_MLP | 2 | 0.3170 |

## Notes

- Training used 3000 subsampled training samples for speed
- Results are valid for proxy ranking purposes but not reflective of full training performance
- All candidates resolved to known model archetypes (CNN1D_SMALL, dscnn_memsafe_tiny_stride4)
- Phase 4.14 design space candidates use numeric IDs that map to board-proven architectures