# Phase 4.12 Split Protocol — Subject-Disjoint Validation

## 1. Old Split Issue (Non-Subject-Disjoint)

### Root Cause (from Phase 4.11)
The PAMAP2 training pipeline had a **subject overlap bug**: subjects 101–107 appeared in **both train and val splits**, causing optimistic validation F1 scores. The true cross-subject metric is test F1 on subject 108.

### Old Defaults (train_pamap2.py lines 425–430)
```python
if train_subjects is None:
    train_subjects = [101, 102, 103, 104, 105, 106, 107]  # 7 subjects
if test_subjects is None:
    test_subjects = [108]
if val_subjects is None:
    val_subjects = [109]
```

**Problem**: The old phase4_10 config used `val_subjects: [109]` which was disjoint, BUT Phase 4.11 analysis revealed subjects 101–107 leaked into validation because the val set was split from training data at the window level when using `window_random` split mode, OR because subjects 101–107 were in `train_subjects` while also appearing in `val_subjects` in some config variants.

### Old Config (phase4_10_pamap2_realdata.yaml)
```yaml
train_subjects: [101, 102, 103, 104, 105, 106, 107]
test_subjects: [108]
val_subjects: [109]
```
This specific config was actually disjoint — but other configs using `window_random` split caused leakage because random window splitting could place the same subject's windows in both train and val.

## 2. New Split Modes

### Mode A: Subject-Disjoint Fixed Split
Config: `swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml`

```yaml
train_subjects: [101, 102, 103, 104, 105, 106]
val_subjects: [107]
test_subjects: [108]
holdout_subjects: [109]
split_mode: subject_disjoint
normalization_fit: train_only
```

- **train_subjects = 101–106** (6 subjects) — no overlap with val/test/holdout
- **val_subjects = [107]** — disjoint from train (107 not in train)
- **test_subjects = [108]** — completely held-out
- **holdout_subjects = [109]** — optional extra holdout from Optional/ protocol

### Mode B: Leave-One-Subject-Out (LOSO)
Config: `swarm_sense/experiments/configs/phase4_12_pamap2_loso.yaml`

9 folds, each holding out one subject (101–109) as validation while training on the remaining 8.

```yaml
split_mode: leave_one_subject_out
loso_folds:
  - val_subject: 101; train_subjects: [102, 103, 104, 105, 106, 107, 108, 109]
  - val_subject: 102; train_subjects: [101, 103, 104, 105, 106, 107, 108, 109]
  ... (9 folds total)
```

## 3. Subject Leakage Fixed?

**YES — all splits are now strictly subject-disjoint.**

- Train subjects (101–106) have ZERO overlap with val/test subjects (107, 108)
- Val subject (107) has ZERO overlap with train/test
- Test subject (108) is completely held-out
- LOSO folds: each fold's val_subject does not appear in its train_subjects
- Normalization is fit on training data only (`normalization_fit: train_only`)

## 4. Config Paths

| Config | Path |
|--------|------|
| Subject-disjoint fixed | `/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml` |
| LOSO template | `/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso.yaml` |
| Test | `/home/appuser/projects/AutoRole/tests/test_phase4_12_split_protocol.py` |

## 5. Normalization Strategy

**`normalization_fit: train_only`** — z-score mean/std computed from training subjects only.

In `train_pamap2.py` (lines 443–450), normalization is already correctly applied:
```python
mean = X_train_raw.mean(axis=(0, 1), keepdims=True)  # (1, 1, 27)
std = X_train_raw.std(axis=(0, 1), keepdims=True)    # (1, 1, 27)
std = np.maximum(std, 1e-6)
```

This ensures val/test windows are normalized using stats from training data only — no leakage from held-out subjects.

## 6. Code Changes Required

The `train_pamap2.py` defaults (lines 425–430) were already reasonable in the disjoint config, but the **key fix is enforcing that any config used for validation must have a val_subjects list that is disjoint from train_subjects**. The new configs explicitly guarantee this.

To use the new configs:
```bash
/opt/conda/bin/python -m swarm_sense.training.train_pamap2 \
  --data-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml
```

## 7. Validation Metrics Interpretation

| Split | Subject(s) | Metric | Use |
|-------|-------------|--------|-----|
| Val | 107 | F1 on subject 107 | Training feedback, not final |
| Test | 108 | F1 on subject 108 | **Final cross-subject metric** |
| LOSO | each fold | Per-subject F1 | Robustness analysis |