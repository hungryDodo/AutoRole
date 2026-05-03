# Phase 4.12 LOSO Sweep Report

## Status: PILOT (2 folds)

This report covers the LOSO (Leave-One-Subject-Out) evaluation for Phase 4.12. Only 2 pilot folds were run due to time constraints. Full 8-fold LOSO remains as future work.

## Folds Run

| Fold | Val Subject | Train Subjects | Test Subject |
|------|-------------|-----------------|--------------|
| 0    | 107         | 101,102,103,104,105,106,109 | 108 |
| 1    | 109         | 101,102,103,104,105,106,107 | 108 |

## Models Evaluated

- **CNN1D_SMALL** (6124 params)
- **dscnn_memsafe_tiny_stride4** (12954 params)

Training: 5 epochs, seed=1, CPU

## Per-Subject F1 Results

| Model | Fold | Val Subject | Val F1   | Test F1 (subject 108) |
|-------|------|------------|----------|----------------------|
| CNN1D_SMALL | 0 | 107 | 0.8294 | 0.4151 |
| dscnn_memsafe_tiny_stride4 | 0 | 107 | 0.8315 | 0.3019 |
| CNN1D_SMALL | 1 | 109 | 0.9396 | 0.3647 |
| dscnn_memsafe_tiny_stride4 | 1 | 109 | 0.9423 | 0.3648 |

## Aggregate Statistics

| Model | Mean Val F1 | Std Val F1 | Mean Test F1 | Std Test F1 |
|-------|-------------|------------|--------------|-------------|
| CNN1D_SMALL | 0.8845 | 0.0551 | 0.3899 | 0.0252 |
| dscnn_memsafe_tiny_stride4 | 0.8869 | 0.0554 | 0.3334 | 0.0315 |

## Model Ranking (by Val F1)

1. dscnn_memsafe_tiny_stride4: 0.8869 ± 0.0554
2. CNN1D_SMALL: 0.8845 ± 0.0551

Difference is not statistically significant (n=2).

## Key Observations

### Critical: Massive Val-vs-Test Gap

The most striking finding is the enormous gap between val_f1 and test_f1:

- **CNN1D_SMALL**: Val F1 = 0.8845, Test F1 = 0.3899 (gap = 0.49)
- **dscnn_memsafe_tiny_stride4**: Val F1 = 0.8869, Test F1 = 0.3334 (gap = 0.55)

This occurs because:
1. **val_subject** is held out from training but **test_subject (108)** is also held out permanently
2. The models never see subject 108 during training, so they perform poorly on it
3. Val F1 measures generalization to a new subject the model WAS trained on (just not as val)
4. Test F1 measures generalization to subject 108 which was never in the training set at all

### Subject 109 Warning

Fold 1 (val=109) produced a warning: "Val has only classes [9] (non-representative). Using train split for val."

This means subject 109's Optional data has only activity class 9 represented in the windows, so the validation is unreliable for that fold.

### LOSO Proper Cross-Subject Evaluation

LOSO correctly reveals what the earlier validation approach (with subjects 101-107 in both train and val) was masking: **generalization to completely unseen subjects is poor**.

The Phase 4.11 finding that "val F1 is optimistic" is confirmed - LOSO val F1 (~0.88) is still much higher than test F1 (~0.36), but the test F1 is the honest metric.

## Caveats

- **PILOT ONLY**: n=2 folds (subjects 107 and 109 as val). Not representative of full LOSO.
- **Only 5 epochs** used for pilot speed; full run would use 10-30 epochs
- **Single seed (1)**; full run should include multiple seeds
- Subject 109 validation fold is unreliable due to single-class issue

## Files

- LOSO runner: `/home/appuser/projects/AutoRole/swarm_sense/training/loso_runner.py`
- Pilot config: `/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso_pilot.yaml`
- Full config: `/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso.yaml`
- Results CSV: `/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/loso/phase4_12_loso_pilot.csv`
- Tests: `/home/appuser/projects/AutoRole/tests/test_phase4_12_loso_runner.py`