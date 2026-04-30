# Phase 2.35 Findings

## Skills Search Results
- `superpowers`: ✅ FOUND at `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/`
- `planning-with-files`: ✅ FOUND at `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/`

### superpowers Sub-Skills Available
- `using-superpowers`: Core skill invocation rules
- `writing-plans`: Plan writing with TDD/bite-sized steps
- `brainstorming`: Ideas-to-design workflow
- `subagent-driven-development`: Recommended for plan execution
- `dispatching-parallel-agents`: For parallel task execution
- `executing-plans`: Inline execution option
- `systematic-debugging`: Debug workflow
- `test-driven-development`: TDD rigid skill
- `verification-before-completion`: Pre-delivery verification

### planning-with-files
- Version 2.35.0 with Manus-style file-based planning
- Active hooks: UserPromptSubmit, PreToolUse, PostToolUse, Stop
- Templates: task_plan.md, findings.md, progress.md
- Security: writes web content to findings.md only (not task_plan.md)

---

# Phase 2.3 Findings (Historical)

## Step 1: Git Status & Dataset Audit

### Git Status
```
Untracked: AGENTS.md, PLAN.md, README.md, SPEC.md, datasets/, docs/, swarm_sense/, etc.
Deleted: argos_sim/ directory and other legacy files
```

### Dataset Audit Results

| Dataset | Path | Status |
|---------|------|--------|
| **UCI_HAR** | `/home/appuser/projects/swarm_research/datasets/UCI_HAR/UCI HAR Dataset/` | ✅ READABLE - confirmed train/test + Inertial Signals |
| **WISDM** | `/home/appuser/projects/swarm_research/datasets/WISDM/WISDM_ar_v1.1/` | ❌ PERMISSION DENIED |
| **PAMAP2** | `/home/appuser/projects/swarm_research/datasets/PAMAP2/PAMAP2_Dataset/Protocol/` | ⚠️ READABLE but parser NOT IMPLEMENTED |
| **MHEALTH** | `/home/appuser/projects/swarm_research/datasets/MHEALTH/MHEALTHDATASET/` | ⚠️ ZIP only, not extracted |
| **MotionSense** | `/home/appuser/projects/swarm_research/datasets/MotionSense/` | ⚠️ Available but no parser |

## Step 3: Preflight Results

### UCI_HAR Preflight
- **Layout detected**: uci_har_nested (auto-detected nested "UCI HAR Dataset/" subdirectory)
- **Issue**: Missing `subject_id_train.txt` / `subject_id_test.txt` (real UCI_HAR uses `subject_train.txt` / `subject_test.txt`)
- **Fix applied**: Updated `parsers/uci_har.py` to try both naming conventions

### WISDM Preflight
- Not executed due to permission denied on WISDM_ar_v1.1 directory

### PAMAP2 Preflight
- Not executed - parser not implemented (Phase 2.4+ candidate)

## Step 4: Limited Preprocess ✅

**UCI_HAR preprocessed successfully**:
```
Input:  /home/appuser/projects/swarm_research/datasets/UCI_HAR/UCI HAR Dataset
Output: /tmp/uci_har_preprocessed/uci_har_windowed.npz
Shape:  (384, 128, 9) — 256 train + 128 test (limit applied)
Classes: 6 activity classes
Subjects: 2 unique in limited sample
```

## Step 5: Real-Data Smoke Profiling ✅

**Dry-Run**: 2 runs planned (mlp × label_only, mlp × full_logits)
**Execute**: **2/2 successful in 3.7s**

### Batch Summary
```json
{
  "total_runs": 2,
  "successful": 2,
  "failed": 0,
  "elapsed_seconds": 3.6723,
  "runs": [
    {"model": "mlp", "representation": "label_only", "status": "success"},
    {"model": "mlp", "representation": "full_logits", "status": "success"}
  ]
}
```

### Bug Fixed During Execution
**File**: `experiments/common/data_loader.py`
**Bug**: Variable reuse bug in `train_val_test_split` when val split creates new train/val subsets
**Symptom**: `IndexError: index 239 is out of bounds for axis 0 with size 231`
**Fix**: Capture original train arrays before reassignment to avoid using already-truncated arrays

## Step 6: Test Results
- `compileall swarm_sense`: ✅ PASSED
- `pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py tests/test_dataset_preflight.py tests/test_preprocess_limits.py tests/test_model_family_smoke.py tests/test_representation_rate_distortion.py`: ✅ **41 passed in 5.85s**

## Phase 2.4 Readiness

### Can Proceed to Phase 2.4 ✅
- Phase 2.3 COMPLETE
- UCI_HAR pipeline validated end-to-end
- data_loader bug fixed (applies to all future splits)

### Known Issues for Phase 2.4
1. **WISDM**: Permission denied on WISDM_ar_v1.1 directory - user may need to chmod or re-extract
2. **PAMAP2**: Parser not implemented - Phase 2.4+ candidate
3. **MHEALTH**: ZIP not extracted

### Suggested Discovery CLI
For future phases, a discovery CLI would help auto-detect dataset paths:
```bash
python -m swarm_sense.datasets.discover --root /home/appuser/projects/swarm_research/datasets
```
This was NOT implemented in Phase 2.3 (scope boundary), but noted for Phase 2.4.

## Files Modified
- `datasets/parsers/uci_har.py`: Added subject file naming fallback
- `experiments/common/data_loader.py`: Fixed val split variable reuse bug

## Files Created
- `docs/planning/findings.md`
- `docs/planning/current_task.md`
- `docs/planning/progress.md`
- `experiments/configs/phase2_3_real_smoke.yaml`
---

## Phase 2.4 Findings (UCI_HAR Real-Data Sweep)

### Model Performance Ranking (UCI_HAR, 5 epochs)
| Model | macro_f1 | params | Notes |
|-------|---------|--------|-------|
| dscnn | **0.9199** | 10720 | Best accuracy + fewest params |
| cnn1d | 0.5973 | 12742 | Moderate accuracy |
| mlp | 0.4673 | 148358 | Worst accuracy + most params |

### Representation Does NOT Affect Trained Model Accuracy
For a given model architecture, macro_f1 is identical across label_only, topk_logits, full_logits, embedding. The representation only affects communication cost (bits), not the trained model's predictive performance.

### label_only = 3 bits dominates
label_only (log2(6) ≈ 2.58 bits, shown as 3.0) achieves identical accuracy to 35-bit topk_logits and uncompressed full_logits. No benefit to higher-bit representations at this dataset scale.

### DS-CNN: Accuracy + Efficiency Winner
- Best accuracy (0.92 macro_f1)
- Fewest parameters (10,720)
- Lowest communication cost (3 bits with label_only)
- No accuracy vs bits trade-off observed at this sweep scale

### Preflight Bug: subject_id naming
- preflight.py checked only `subject_id_*.txt`
- Real UCI_HAR has `subject_*.txt` (no `_id_` prefix)
- Same issue existed in parser (fixed Phase 2.3) — now fixed in preflight too

### Model Naming Consistency
- phase2_4_sweep.yaml initially had `cnn` and `lstm` (wrong)
- Correct names per registry: `mlp`, `cnn1d`, `dscnn`
- SPEC.md mentions "1D-CNN" and "DS-CNN" — registry uses `cnn1d` (confirmed in experiments/README.md line 25: "Models: mlp, cnn1d, dscnn")
