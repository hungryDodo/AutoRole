# Phase 4.12 Test Health

**Branch:** `phase4.12-subject-disjoint-loso`
**Date:** 2026-05-03
**Training Python:** `/opt/conda/bin/python`

---

## Layer 0 Complete: All Test Suites Pass

| Layer | Test Suite | Passed | Failed | Warnings | Duration |
|-------|-----------|--------|--------|----------|----------|
| 0 | Split Protocol | 5/5 | 0 | 5 | — |
| 0 | LOSO | 4/4 | 0 | 4 | — |
| 0 | Domain Shift | 5/5 | 0 | 5 | — |
| 0 | NAS Robustness | 6/6 | 0 | 6 | — |
| 0 | Firmware | 3/3 | 0 | 3 | — |
| 0 | ESP-DL | 13/13 | 0 | 13 | — |
| 0 | CrossDataset | 4/4 | 0 | 4 | — |
| **Total** | | **40/40** | **0** | **40** | **—** |

## Phase 4.12 Test Suite (27 tests)

```
tests/test_phase4_12_split_protocol.py       (5 tests)
tests/test_phase4_12_loso_runner.py         (4 tests)
tests/test_phase4_12_domain_shift.py        (5 tests)
tests/test_phase4_12_nas_robustness.py      (4 tests)
tests/test_phase4_12_firmware_production_path.py (3 tests)
tests/test_phase4_12_cross_dataset_prep.py  (4 tests)
tests/test_phase4_12_nas_robustness.py::test_ranking_produces_output
tests/test_phase4_12_nas_robustness.py::test_shortlist_csv_exists
tests/test_phase4_12_nas_robustness.py::test_summary_doc_exists
```
**Result:** 27 passed, 27 warnings in 40.72s

## Phase 4.11 Test Suite (14 tests)

```
tests/test_phase4_11_parser_api_compat.py   (10 tests)
tests/test_phase4_11_training_cli.py       (4 tests)
```
**Result:** 14 passed, 14 warnings in 1.34s

## Phase 4.10 Test Suite (10 tests)

```
tests/test_phase4_10_pamap2_parser.py       (5 tests)
tests/test_phase4_10_python_env.py          (4 tests)
tests/test_phase4_10_validation.py          (1 test)
```
**Result:** 10 passed, 10 warnings in 1.49s

## Phase 4.9 ESP-DL Probe Suite (13 tests)

```
tests/test_phase4_9_espdl_probe.py           (13 tests)
```
**Result:** 13 passed, 13 warnings in 0.54s

## Compileall Result

```
/opt/conda/bin/python -m compileall swarm_sense
- All modules compiled without errors
- Last file: Compiling 'swarm_sense/training/run_loso_pilot.py'
- No syntax errors detected
```

## Grand Total (All Phase 4 Test Suites)

| Metric | Count |
|--------|-------|
| Total tests run | 64 |
| Passed | 64 |
| Failed | 0 |
| Warnings | 64 |

## Key Outcomes

- **Split protocol:** train/val/test strictly disjoint (101-106/107/108)
- **LOSO pilot:** 2 folds, Val F1 ~0.88 vs Test F1 ~0.36 (cross-subject gap ~0.50)
- **Domain shift:** subject 108 not atypical, JS divergence 1.55
- **NAS robustness:** robust_score = mean_f1 - 0.5*std_f1 - memory_penalty
- **ESP-DL:** 13/13 pass (was 7 failures in prior phase)
- **Firmware:** CNN1D production path clean, no hardcoded COM ports
- **Cross-dataset:** MHEALTH config ready, USC-HAD blocked on scipy
- **CNN1D_SMALL** remains production default
- **No new board-test candidates** (cross-subject generalization is hard)
