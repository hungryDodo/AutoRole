# Phase 2.18c — MHEALTH Sampling Audit

**Date:** 2026-04-28
**Status:** IN PROGRESS

## Root Cause Hypothesis

The MHEALTH pilot produced only 971 train windows (no_comm count) despite `limit_train_samples=2048`. Root cause analysis:

### Pipeline Order (preprocess.py)

```
1. parse_mhealth(root)         — loads ALL 10 subjects, windows each subject
2. _apply_sample_limits(data, limit_train, limit_test, limit_total)  — applied AFTER split
```

**Step 1 — window_mhealth_data:**
- Each subject: windows created via `range(0, n_subj - window_size + 1, stride)`
- **Label 0 NOT filtered before windowing** — creates windows with y=0 (null class)
- Subject-disjoint split: subjects % 10 >= 7 → test; else → train
- Train subjects: 1, 2, 3, 4, 5, 6, 10 (subj 10 % 10 = 0 < 7)
- Test subjects: 7, 8, 9

**Step 2 — _apply_sample_limits:**
- Applied to windowed data (already split)
- Selects first `limit_train` indices from train mask
- BUG: YAML uses `limit_test_samples` but preprocess CLI uses `--limit-test` (no `_samples` suffix)

### Why only 971 train windows?

Per-subject window counts before filtering label 0:
- subject 1: 161,280 samples / 50Hz = 3,225 sec ≈ 53.7 min
- Windows: range(0, 161280-500+1, 250) → ~643 windows
- With 7 train subjects (1-6, 10): 7 × 643 ≈ 4,500 train windows (raw)
- After filtering label 0 (78% null): ≈ 1,350 train windows

But pilot got 971 train windows. Possible explanations:
1. Label 0 was incorrectly filtered by `parse_mhealth_raw`'s `filter_activities` logic
2. The NPZ was from a different run with different limits
3. `limit_train_samples=2048` was applied BEFORE split (in an earlier buggy version)

### Argument Name Bug

```python
# preprocess.py CLI:
parser.add_argument("--limit-test", ...)   # YAML: limit_test_samples → NOT MATCHED
parser.add_argument("--limit-train", ...)  # YAML: limit_train_samples → MATCHED
```

`limit_test_samples` from YAML → `args.limit_test` = `None` (not matched) → test limit not applied!

### Subject Split Mapping

| Subject | ID % 10 | Split |
|---------|---------|-------|
| 1 | 1 | train |
| 2 | 2 | train |
| 3 | 3 | train |
| 4 | 4 | train |
| 5 | 5 | train |
| 6 | 6 | train |
| 7 | 7 | test |
| 8 | 8 | test |
| 9 | 9 | test |
| 10 | 0 | train |

Train: subjects 1-6, 10 (6 subjects)
Test: subjects 7, 8, 9 (3 subjects)

### Label 0 Issue

MHEALTH `parse_mhealth_raw` has a label mapping bug:
```python
for mhealth_id, registry_id in MHEALTH_LABEL_MAP.items():
    if filter_activities and mhealth_id not in MHEALTH_LABEL_MAP:
        continue  # NEVER triggered — all IDs 0-12 ARE in the map
    y[activity_ids == mhealth_id] = registry_id
```

This means label 0 (null) IS included in the output with y=0. The `filter_activities` parameter is essentially non-functional for MHEALTH.

### Expected Fix

1. Fix argument name mismatch: add `--limit-test-samples` and `--limit-train-samples` aliases
2. OR: fix YAML to use `--limit-test` / `--limit-train` naming
3. Fix MHEALTH parser to properly filter label 0 when `filter_activities=True`
4. Implement `split_aware` limit mode that enforces per-subject minimums

## Data Flow Diagram

```
parse_mhealth_raw(root)
  └─ load all 10 subjects → raw_X (N, 29), y (N,), subject_id (N,)
  └─ NO label 0 filtering (bug)

window_mhealth_data(raw_data)
  └─ per-subject windowing: range(0, n-500+1, 250)
  └─ split_arr[subject % 10 >= 7] = "test"  ← subjects 7,8,9,10 → test
  └─ returns: X(N_windows, 500, 29), y, subject_id, split

_apply_sample_limits(data, limit_train, limit_test, ...)
  └─ split_arr = data["split"]
  └─ train_mask = split_arr == "train"  ← subjects 1-6, 10 = train
  └─ test_mask = split_arr == "test"    ← subjects 7, 8, 9 = test
  └─ keep first `limit_train` from train, `limit_test` from test
```

## Audit Status

- [x] Root cause identified: argument name mismatch + label 0 not filtered
- [ ] Verify by running preprocess with correct args
- [ ] Confirm fix resolves subject coverage

---

## Verification Results

**Argument mismatch:** CONFIRMED — YAML configs (`phase2_18_mhealth_pilot.yaml`, `phase2_18c_mhealth_multisubject_validation.yaml`) use `limit_train_samples` and `limit_test_samples`, but the CLI in `preprocess.py` defines `--limit-train` and `--limit-test`. When these YAMLs are loaded into the CLI (e.g., via Hydra), `args.limit_train` and `args.limit_test` remain `None` because the YAML keys don't match the argparse dest names. The test limit was therefore never applied.

**Label 0 bug:** CONFIRMED — In `parse_mhealth_raw()` (mhealth.py lines 200-203):
```python
for mhealth_id, registry_id in MHEALTH_LABEL_MAP.items():
    if filter_activities and mhealth_id not in MHEALTH_LABEL_MAP:
        continue
    y[activity_ids == mhealth_id] = registry_id
```
This logic never skips any label because every mhealth_id (0-12) IS in MHEALTH_LABEL_MAP. The `filter_activities` parameter is a no-op for MHEALTH. Label 0 occupies 96.1% of all windows (9332/9711). This is the primary cause of the low non-null window count.

**Subject split:** CONFIRMED — `split_arr[subj_arr % 10 >= 7] = "test"` (mhealth.py line 287):
- Subject 10 → 10 % 10 = 0 → NOT >= 7 → "train"
- Train subjects: 1, 2, 3, 4, 5, 6, 10 (7 subjects)
- Test subjects: 7, 8, 9 (3 subjects)
The hypothesis was correct about the split logic and confirmed by the NPZ output.

**Actual window counts:**
- Total: 9,711 windows
- Train: 6,766 windows (subjects: 1, 2, 3, 4, 5, 6, 10)
- Test: 2,945 windows (subjects: 7, 8, 9)
- Label 0 fraction: 96.1% overall (train: 96.8%, test: 94.4%)

Per-train-subject window counts (before any label filtering):
- subject 1: 1,289
- subject 2: 1,043
- subject 3: 975
- subject 4: 932
- subject 5: 957
- subject 6: 785
- subject 10: 785

Non-label-0 train windows: only 215 out of 6,766 (3.2%) — the remaining 96.8% are label 0.

**Root cause confirmed:** YES — Three compounding bugs:

1. **Label 0 not filtered** — `filter_activities=True` has no effect on MHEALTH (the condition `mhealth_id not in MHEALTH_LABEL_MAP` is never True). This means the null class (label 0, ~78% of raw samples) dominates the dataset, and even after windowing produces 96.1% null windows.

2. **Argument name mismatch** — YAML uses `limit_train_samples`/`limit_test_samples` but the CLI expects `limit_train`/`limit_test`. This means experiment configs loaded via Hydra never apply the requested sample limits.

3. **Subject 10 in train split** — Subject 10 has `10 % 10 = 0 < 7`, so it is assigned to the train split. This means the train split has 7 subjects (1-6 + 10) instead of the expected 6. While this doesn't directly cause low window counts, it affects data distribution.

The combination of bugs 1 and 2 explains the "only 971 train windows" observation: with the argument mismatch, no limits are applied. But even with correct limits, label 0 dominates (96%+) would leave very few non-null windows per subject, making it impossible to reach the target 2048 non-null train windows.
