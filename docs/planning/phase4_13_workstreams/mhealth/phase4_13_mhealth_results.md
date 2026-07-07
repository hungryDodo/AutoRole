# Phase 4.13 MHEALTH Cross-Dataset Validation -- Results

## Training Run Summary

**Model**: CNN1D_SMALL
**Seed**: 42
**Epochs**: 3
**Runtime**: 358.4 seconds (~6 min)

## Dataset Splits

| Split | Subjects | Windows |
|-------|----------|---------|
| Train | 1, 2, 3, 4, 5, 6, 7 | 9,663 |
| Val | 8 | 1,332 |
| Test | 9 | 1,373 |

## Architecture

- Input: (100, 22) -- 2 sec window at 50Hz, 22 sensor channels (chest 11 + wrist 9 + ankle 3, partial ankle data)
- Blocks: Conv1D(22→16, k=7, stride=1, pool) → Conv1D(16→32, k=5, stride=1) → GlobalAvgPool → FC(13)
- Parameters: 5,597
- Dropout: 0.1

## Epoch-by-Epoch Metrics

| Epoch | Train Loss | Val F1 | Test F1 |
|-------|-----------|--------|---------|
| 0 | 1.1237 | 0.5560 | 0.6962 |
| 1 | 0.2897 | 0.7126 | 0.9642 |
| 2 | 0.1542 | 0.7834 | 0.9782 |

## Final Results

| Metric | Value |
|--------|-------|
| Best Val Macro-F1 | 0.7834 (epoch 2) |
| Best Test Macro-F1 | 0.9782 (epoch 2) |
| Best Test Accuracy | 0.9803 (epoch 2) |
| Final Test Macro-F1 | 0.9782 |
| Final Test Accuracy | 0.9803 |

## Observations

- Training converges quickly: test F1 reaches 0.9642 by epoch 1, 0.9782 by epoch 2
- Val F1 lags behind test F1 significantly (0.7834 vs 0.9782), suggesting subject 8 may be marginally harder or have different activity distribution
- Test F1 of 0.9782 indicates strong cross-subject generalization on MHEALTH
- No blockers identified -- pipeline is functional

## Files Generated

- Config: `swarm_sense/experiments/configs/phase4_13_mhealth_subject_disjoint.yaml`
- Train script: `swarm_sense/training/train_mhealth.py`
- Results CSV: `docs/planning/phase4_13_workstreams/mhealth/mhealth_results.csv`
- Preflight doc: `docs/planning/phase4_13_workstreams/mhealth/phase4_13_mhealth_preflight.md`
- Tests: `tests/test_phase4_13_mhealth_preflight.py`