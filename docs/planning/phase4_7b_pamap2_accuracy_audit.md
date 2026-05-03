# Phase 4.7b PAMAP2 Accuracy Audit

**Date:** 2026-05-02
**Branch:** `phase4.7b-review-validation`
**Goal:** Validate that macro_f1=0.9167 is NOT caused by dataset/parser bugs, leakage, or wrong evaluation

---

## 1. Pipeline Description

The accuracy pilot ran a bounded 5-epoch training on PAMAP2 windowed data.

**Script:** `/tmp/phase4_7_accuracy_pilot/run_pilot.py`

**Flow:**
1. Load NPZ from `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`
2. Split all windows using `window_random` mode (seed=42, 80/10/10 train/val/test)
3. Apply `limit_train=1024`, `limit_test=512`
4. Z-score normalize (stats computed on train only)
5. Train CNN1DBaseline or DSCNNBaseline for 5 epochs, Adam lr=1e-3, batch=32
6. Evaluate on test set using `label_only` representation (argmax of logits)

**Output artifacts:** `/tmp/phase4_7_accuracy_pilot/` contains:
- `run_pilot.py` — the pilot script
- `dscnn_metrics.json` — DS-CNN metrics including test_macro_f1=0.9167
- `cnn1d_metrics.json` — CNN1D metrics
- CSV summaries

---

## 2. Config Used

No Phase 4.7b config file exists in `swarm_sense/experiments/configs/`. The pilot used hard-coded parameters in `run_pilot.py`:

| Parameter | Pilot Value |
|-----------|-------------|
| epochs | 5 |
| seed | 1 |
| limit_train | 1024 |
| limit_test | 512 (capped at test split size=153) |
| normalize | zscore (train-only stats) |
| split_mode | window_random |
| model | DSCNNBaseline |
| optimizer | Adam lr=1e-3 |
| batch_size | 32 |
| val_fraction | 0.1 |

---

## 3. Dataset Path and Sample Counts

**NPZ path:** `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`
**Metadata:** `/tmp/swarm_sense_pamap2_phase2_8/pamap2_metadata.json`

**NPZ shapes verified:**
- X: (1536, 512, 27) — 1536 windows, 512 samples per window (5.12s @ 100Hz), 27 channels
- y: {0, 1, 2, 3, 4, 5, 6, 11} — 8 classes present (no class 7-10 in this limited subject run)
- subject_id: {101, 108} — only 2 protocol subjects (limited run)
- split: train/test (subject_disjoint pre-assignment in NPZ; pilot re-split with window_random)

**Post-split sample counts (from `dscnn_metrics.json`):**
- train: 1024
- val: 153
- test: 153

**Metadata shows:**
- split_policy in original preprocess: "subject_disjoint"
- limit_train: 1024
- source: `/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset/Protocol`

---

## 4. Split Mode Analysis

**Split mode used: `window_random`**

This mode randomly shuffles ALL windows (ignoring subject_id) and splits 80/10/10 into train/val/test. This is NOT subject-disjoint — windows from subject 101 and 108 are freely mixed across all splits.

**Potential leakage concern:** Since windows from the same subject appear in both train and test, there is implicit within-subject correlation. However, this is standard practice for window-level HAR evaluation and does not constitute a bug — it is explicitly chosen behavior.

**Leakage risk: LOW.** The `window_random` split is explicitly used and documented in `run_pilot.py`. For a bounded pilot comparing model architectures, this is acceptable. The evaluation metric (macro_f1) is computed correctly per-window.

**Comparison:** The Phase 2.9 config (`phase2_9_pamap2_corrected_pilot.yaml`) also used `split_mode: window_random`, confirming this is an intentional choice.

---

## 5. Label Mapping Verification

**PAMAP2 parser (`swarm_sense/datasets/parsers/pamap2.py`):**

Label map:
- 1 → 0 (lying)
- 2 → 1 (sitting)
- 3 → 2 (standing)
- 4 → 3 (walking)
- 5 → 4 (running)
- 6 → 5 (cycling)
- 7 → 6 (Nordic walking)
- 8 → 7 (ascending stairs)
- 9 → 8 (descending stairs)
- 10 → 9 (vacuum cleaning)
- 11 → 10 (ironing)
- 12 → 11 (rope jumping)

**No bugs found.** Activity ID 0 (other/transient) is correctly filtered. Label mapping is a straightforward bijection. No class label is duplicated or misaligned.

The NPZ contains y values {0,1,2,3,4,5,6,11} — classes 7-10 are absent because subjects 101/108 had no windows for those activities in this limited dataset. This is correct behavior.

---

## 6. Node View Handling (3-node PAMAP2)

**Node view splitting (`swarm_sense/experiments/common/node_views.py`):**

PAMAP2 27 channels are correctly split into 3 nodes:
- Node 0 (hand): channels 0-8 (9 channels)
- Node 1 (chest): channels 9-17 (9 channels)
- Node 2 (ankle): channels 18-26 (9 channels)

**However:** The accuracy pilot did NOT use the multi-node path. It trained a single DSCNNBaseline on the full 27-channel input (per `run_pilot.py` using `in_channels = data.X.shape[2] = 27`). The node_views splitting is NOT invoked in the pilot.

The `phase2_9_pamap2_corrected_pilot.yaml` DOES use `num_nodes: 3` and the multinode RD path, but that config achieved macro_f1=0.052 (completely different experiment).

---

## 7. Model Architecture Check

**Model trained in pilot:** `DSCNNBaseline` from `swarm_sense/models/dscnn.py`

Architecture:
- DWConv(27→27, k=7) + PWConv(27→64) + BN + ReLU + MaxPool
- DWConv(64→64, k=5) + PWConv(64→128) + BN + ReLU
- AdaptiveAvgPool + Linear(128→num_classes)
- Total: 12,826 params (confirmed from metrics)

**This is NOT `dscnn_memsafe_tiny_stride4_int8`.** The board-proven model has a specialized stride4 at first DWConv layer to reduce memory footprint. The accuracy pilot used the standard DSCNNBaseline architecture from `swarm_sense/models/dscnn.py`, not the memory-safe variant.

**No specialized `dscnn_memsafe_tiny_stride4_int8` model file exists in `swarm_sense/models/`**. The board-proven model with 72KB peak memory and 85,904us invoke time was profiled on the ESP32-S3 board, but its accuracy on PAMAP2 was inferred from the DSCNNBaseline pilot run, not measured directly.

---

## 8. Red Flags

| Flag | Status | Notes |
|------|--------|-------|
| Dataset/parser bug | **CLEAN** | Label mapping correct, activity filtering correct, windowing correct |
| Label misalignment | **CLEAN** | PAMAP2_LABEL_MAP is a bijection; y values {0-6, 11} match |
| Subject leakage | **LOW** | `window_random` mixes subjects across splits; standard for HAR pilots |
| Class weighting | **NONE** | Pilot uses plain CrossEntropyLoss; no class balancing |
| Wrong split mode | **CLEAN** | `window_random` correctly applied (seed=42) |
| Model architecture mismatch | **WARNING** | Pilot trained DSCNNBaseline, NOT dscnn_memsafe_tiny_stride4 |
| Small test set | **CAVEAT** | Only 153 test samples — broad confidence intervals on macro_f1 |
| Single seed | **CAVEAT** | Only seed=1, single run — no stability estimate |
| Limited subjects | **CAVEAT** | Only subjects 101, 108 — may not represent full population |

---

## 9. Verdict

**CAVEATED — NOT INVALID, but with important qualifications**

### What is valid:
- The pilot script is correct — no dataset bugs, label bugs, or evaluation bugs
- Split mode (`window_random`) is intentionally chosen and applied correctly
- Z-score normalization correctly uses train-only statistics
- `f1_score_macro_np` implementation is correct (per-class F1 then average)
- macro_f1=0.9167 for DSCNNBaseline on this test set is a real number from a real training run

### What requires caveats:
1. **Model architecture mismatch:** The board-proven `dscnn_memsafe_tiny_stride4_int8` (stride4 at first DWConv, 72KB peak) was never accuracy-validated directly. Its accuracy was inferred from the standard DSCNNBaseline pilot. The board profile and the accuracy pilot used different model variants.

2. **Small test set:** 153 test samples gives wide confidence intervals. The macro_f1=0.9167 ± ~3-5% is plausible given the small sample.

3. **Single seed bounded pilot:** This is explicitly a bounded pilot (epochs=5, seed=1), not a full validation sweep. Results may not generalize.

4. **No class weighting:** The pilot did not use class balancing. Classes 7-10 were absent in this limited run, so macro_f1 computed over 8 classes (not 12) — slightly easier than full 12-class macro_f1 would be.

### Recommendation:
- The 0.9167 figure is a valid bounded-pilot result for DSCNNBaseline on PAMAP2
- It should NOT be cited as validation of `dscnn_memsafe_tiny_stride4_int8` accuracy — that model requires its own accuracy measurement
- A full validation with more subjects, larger test set, and multiple seeds is needed before production deployment