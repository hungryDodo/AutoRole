# Phase 4.16c Training Summary

## Training Configuration

- **Model**: CNN1D_SMALL
- **Dataset**: PAMAP2 (subject-disjoint split)
- **Window Size**: 1.0 sec
- **Stride**: 0.5 sec
- **Train Subjects**: 101-107
- **Val Subject**: 108
- **Test Subject**: 109
- **Epochs**: 30
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-4)
- **Scheduler**: ReduceLROnPlateau (mode=max, factor=0.5, patience=5)
- **Batch Size**: 64

## Data Statistics

- Train: (29970, 100, 27)
- Val: (5100, 100, 27)
- Test: (1370, 100, 27)

## Results

| Metric | Value |
|--------|-------|
| **Best Val Accuracy** | 64.02% (0.6402) |
| **Test Accuracy** | 29.78% |
| **Final Learning Rate** | 0.001 |
| **Final Training Loss** | 0.0902 |

## Checkpoint

- **Path**: `/home/appuser/projects/AutoRole/checkpoints/cnn1d_small_pamap2_subject_disjoint.pt`
- **Model Parameters**: 9,036

## Notes

- NaN imputation applied (replaced with 0 for sensor dropouts)
- Z-score normalization applied (computed from training data only)
- Learning rate scheduler triggered due to val accuracy plateau
- Significant val-test gap suggests subject-disjoint domain shift (subject 109 has different activity patterns than subjects 101-108)