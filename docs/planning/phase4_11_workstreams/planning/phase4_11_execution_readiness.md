# Phase 4.11 Execution Readiness

**Generated**: 2026-05-03
**Branch**: `phase4.10-real-pamap2-validation`
**Status**: PLANNING COMPLETE - awaiting executor

---

## Current Blocker Status

| Blocker | Severity | Status | Notes |
|---------|----------|--------|-------|
| NAS dimension mismatch `[128,9]` vs `[100,27]` | P0 | OPEN | Must be resolved before NAS training |
| Domain shift (val F1 0.81-0.94 vs test F1 0.25-0.47) | P1 | OPEN | Needs diagnosis |
| Parser API mismatch (class vs function export) | P1 | OPEN | CWRUParser/MHEALTHParser imports failing |

---

## P0 Blocker: NAS Dimension Mismatch

**Root cause**: NAS configs and search runner hardcode `[128, 9]` (128 timesteps, 9 channels) but real PAMAP2 data is `[100, 27]` (100 timesteps, 27 channels).

**Impact**:
- NAS training produces broken val F1 (~0.0029) due to shape mismatch
- Test F1 appears reasonable (0.6372) but is spurious artifact
- Real-shape NAS candidates cannot be evaluated until fix is applied

**Shape Fix Validation**:
Before running full NAS, executor must verify:
1. All `[128, 9]` references found and updated to `[100, 27]`
2. Search runner accepts `[100, 27]` shape without error
3. Small pilot train (1 seed, 1 epoch) produces non-broken val F1 (>0.5)

---

## P1 Blocker: Parser API Mismatch

**Root cause**: `CWRUParser` and `MHEALTHParser` exported as functions, not classes. Phase 4.9 tests expect class imports.

**Impact**: Phase 4.9 tests fail on import.

**Fix verification**:
```bash
python -c "from datasets import CWRUParser, MHEALTHParser; print('OK')"
```

---

## P1 Blocker: Domain Shift

**Root cause**: Train on subjects 101-107, test on subject 108. Label and feature distributions differ across subjects.

**Impact**: Val F1 ~0.94 but test F1 ~0.36-0.37. Large generalization gap.

**Diagnosis steps** (Workstream 2):
1. Per-subject label distribution table
2. Per-subject feature mean/std
3. Class coverage per subject (which classes present/absent per subject)
4. Written recommendation (e.g., leave-one-subject-out sweep)

---

## Readiness Checklist

### Phase 4.11 Can Begin When:
- [x] This plan document written
- [x] Execution readiness checklist written
- [ ] P0 NAS dimension mismatch audited (find all `[128, 9]` refs)
- [ ] P1 Parser API fix applied and verified
- [ ] P1 Domain shift diagnosis initiated

### Layer 1 Commands

**If shape fix succeeds** (P0 resolved):

```bash
# Shape-aware NAS run
cd /home/appuser/projects/AutoRole
/opt/conda/bin/python -m train.nas_search --shape 100_27 --samples 1000 --top-k 50

# Baseline repeat (2 seeds, 10 epochs)
cd /home/appuser/projects/AutoRole
/opt/conda/bin/python -m train.baseline_repeat --seeds 42,123 --epochs 10 --models cnn1d_small,dscnn_tiny_stride4
```

**If shape fix fails**:

> **NOTE**: NAS training CANNOT proceed until dimension mismatch is resolved. All NAS results will be invalid (broken val F1). Execute Workstream 2 (domain shift diagnosis) and Workstream 3 (parser API fix) first.

### Layer 2 Commands

```bash
# Domain shift diagnosis
cd /home/appuser/projects/AutoRole
/opt/conda/bin/python -c "
from datasets.pamap2 import PAMAP2Parser
from utils.subject_analysis import per_subject_label_dist, per_subject_feature_stats, class_coverage_per_subject
parser = PAMAP2Parser('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/')
subjects = list(range(101, 109))
for s in subjects:
    windows = parser.load_subject(s)
    print(f'Subject {s}: {len(windows)} windows')
print('Class coverage:', class_coverage_per_subject(parser, subjects))
"
```

### Layer 3 Commands (Board Deployment)

```bash
# Firmware build (ESP-IDF only)
/home/appuser/projects/AutoRole
source ~/esp/esp-idf/export.sh
idf.py build
```

---

## Summary

**Phase 4.11 is ready to execute once the P0/P1 blockers are acknowledged.**

- P0 (NAS shape fix) is the critical path — must succeed before NAS training
- P1 (parser API) is a clean fix, low risk
- P1 (domain shift) is diagnostic work that does not block other workstreams
- Workstreams 1, 2, 3, and 4 can run in parallel (independent)

**Executor action required**:
1. Acknowledge blockers
2. Start Workstream 3 (parser API fix) — lowest risk, fastest win
3. Start Workstream 2 (domain shift diagnosis) — no dependency
4. Start Workstream 1 (NAS shape fix audit) — critical path
5. Start Workstream 4 (baseline repeat) — no dependency
