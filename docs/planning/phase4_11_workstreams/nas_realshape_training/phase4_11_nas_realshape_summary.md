# Phase 4.11 Layer 1: NAS Real-Shape Training Results

**Date:** 2026-05-03
**Run Type:** PILOT (top-5 candidates only, due to time constraints)
**Shape:** [100, 27] -- confirmed correct
**Epochs:** 10 | **Seed:** 1 | **Dataset:** phase4_10_pamap2_realdata.yaml

---

## Key Findings

### Critical Issue: Non-Representative Validation Set

The validation set (subject 109) contains only **9 of 12 activity classes** (missing classes 7, 8, 10).
This causes:
- `best_val_macro_f1` to select checkpoints that overfit to the val subset
- `best_test_f1` to be unreliable as a model selection metric
- Very large val/test F1 gaps (e.g., val=0.94, test=0.41 for CNN1D_SMALL)

**Reliable metric: `final_test_macro_f1`** (test F1 at epoch 10).

---

## Training Results

| Candidate | Model Key | Family | Params | best_val_f1 | best_test_f1 | **final_test_f1** | Time (s) |
|-----------|-----------|--------|--------|-------------|--------------|-------------------|----------|
| nas_candidate_01 | nas_rank01 | CNN1D | 5,020 | 0.7458 | 0.3057 | **0.2683** | 110.8 |
| nas_candidate_02 | nas_rank02 | DSCNN | 1,904 | 0.6001 | 0.3659 | **0.3679** | 342.7 |
| nas_candidate_03 | nas_rank03 | CNN1D | 3,964 | 0.8395 | 0.1975 | **0.1845** | 113.9 |
| nas_candidate_04 | nas_rank04 | CNN1D | 13,276 | 0.9427 | 0.2634 | **0.2634** | 123.6 |
| nas_candidate_05 | nas_rank05 | CNN1D | 14,460 | 0.8048 | 0.3238 | **0.2555** | 114.6 |
| **CNN1D_SMALL** | (baseline) | CNN1D | ~27K | 0.9451 | 0.3873 | **0.4097** | 81.5 |

---

## Comparison vs Baseline

**Baseline CNN1D_SMALL final_test_f1 = 0.4097**

| Candidate | vs CNN1D_SMALL | Beats Baseline? |
|-----------|----------------|-----------------|
| nas_candidate_01 | -0.1414 | NO |
| nas_candidate_02 | -0.0418 | NO |
| nas_candidate_03 | -0.2252 | NO |
| nas_candidate_04 | -0.1463 | NO |
| nas_candidate_05 | -0.1542 | NO |

**No NAS candidate beats the CNN1D_SMALL baseline.**

nas_candidate_02 (DSCNN, nas_rank02) is the closest at 0.3679 (-0.04 vs baseline).

---

## Architecture Details

| Candidate | ch0 | ch1 | kernel | stride | pool | norm |
|-----------|-----|-----|--------|--------|------|------|
| nas_candidate_01 | 4 | 16 | 11 | 4 | False | batchnorm |
| nas_candidate_02 | 16 | 16 | 11 | 4 | False | layernorm |
| nas_candidate_03 | 8 | 8 | 11 | 1 | True | layernorm |
| nas_candidate_04 | 32 | 8 | 11 | 4 | False | layernorm |
| nas_candidate_05 | 4 | 32 | 11 | 4 | False | layernorm |

---

## Dimension Mismatch Status

**RESOLVED.** All candidates trained successfully with input shape [100, 27]:
- Data: X_train.shape = (52456, 100, 27)
- NAS model forward: expects (B, W, C) permuted to (B, C, W)
- No dimension mismatch errors observed

---

## Analysis: Why Are Test F1 Scores Low?

1. **Val set unrepresentative**: Subject 109 (Optional data) has only 9 of 12 classes. The code splits val from train, but the resulting val still has a different class distribution than test (subject 108).

2. **Model selection is unreliable**: Using `best_val_f1` as checkpoint criterion selects epochs that happened to do well on the val subset, not generalizable epochs. This is confirmed by the massive val/test gap (0.94 vs 0.41 for CNN1D_SMALL).

3. **Low NAS candidate performance**: Even nas_candidate_02 (best NAS final_test_f1=0.3679) underperforms CNN1D_SMALL. The zero-shot NAS ranking (based on surrogate models) did not transfer to actual training performance on this split.

4. **Phase 4.10 comparison**: Phase 4.10 broken NAS (nas_rank01) achieved 0.6372 test F1 with the WRONG shape [128,9]. The current run with correct [100,27] shape achieves only 0.2683 for the same model. This is paradoxical -- the "correct" shape performs WORSE. This suggests either:
   - The Phase 4.10 result was obtained under different data splits or training conditions
   - The val set issue compounds over time, causing worse model selection
   - Something else in the training pipeline differs between runs

---

## Recommendations

1. **Fix val split**: Use a more robust cross-subject split where val has all 12 classes, or use a held-out portion of training data for val selection rather than subject 109.

2. **Use final epoch or averaging**: For model comparison, use `final_test_f1` or average test F1 across the last 3 epochs to reduce val-selection bias.

3. **Extend training**: 10 epochs may be insufficient for NAS candidates with small channel counts (e.g., ch0=4). Try 30 epochs.

4. **Try subject-based train/val split**: Instead of subject 109 for val, use a random split from train (e.g., 90/10) or use multiple subjects for val.

---

## Output Files

All CSVs written to: `docs/planning/phase4_11_workstreams/nas_realshape_training/`
- CNN1D_SMALL_s1.csv
- nas_candidate_01_s1.csv
- nas_candidate_02_s1.csv
- nas_candidate_03_s1.csv
- nas_candidate_04_s1.csv
- nas_candidate_05_s1.csv

---

## Flags

- **PILOT**: Yes (top 5 of 10, due to time; each ~110-340s)
- **real_shape**: True (shape [100, 27] confirmed)
- **Dimension mismatch**: RESOLVED (no errors)
- **Val issue**: KNOWN (non-representative val)
- **Beats baseline**: NO (all NAS candidates underperform CNN1D_SMALL)
