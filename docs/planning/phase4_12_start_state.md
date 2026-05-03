# Phase 4.12 Start State

**Branch:** `phase4.12-subject-disjoint-loso`
**Created from:** `phase4.10-real-pamap2-validation` (HEAD: `45c0f0b`)
**Date:** 2026-05-03
**Training Python:** `/opt/conda/bin/python`
**Data Root:** `/home/appuser/projects/datasets`

---

## Phase 4.11 Summary (source: 45c0f0b)

| Item | Result |
|------|--------|
| NAS shape fix | `[128,9]` → `[100,27]`, 955 feasible, top-50 CSV |
| Parser API | 26 passed, 0 failed (was 19 failures) |
| Domain shift root cause | Non-subject-disjoint val split (101-107 in train+val) |
| Baseline repeat | +0.3% was noise, CNN1D_SMALL confirmed better |
| Real-shape NAS | Top 5 trained, CNN1D_SMALL (0.4097) best, no candidate beats |
| Memory Pareto | 14/50 in 64KB, CNN1D_SMALL remains Pareto optimal |
| CNN1D_SMALL default | YES - remains production default |

## Known Blockers

1. **P0: Subject-disjoint evaluation** — val split from train subjects gives optimistic F1; need LOSO sweep
2. **P1: Domain shift** — subject 108 test F1 much lower than val F1; root cause is non-subject-disjoint val split
3. **Pre-existing: ESP-DL probe test failures** — 7 tests fail due to field naming mismatch (`espdl_available` vs `esp_dl_available`)

## Pre-Phase 4.12 Known Facts

- CNN1D_SMALL_INT8: 38,615 us, 64KB, Val F1 ~0.9455, Test F1 ~0.41 (subject 108, non-LOSO)
- dscnn_memsafe_tiny_stride4_INT8: 85,904 us, 64KB, Val F1 ~0.9422, Test F1 ~0.28 (non-LOSO)
- Phase 4.12 must fix evaluation protocol before new board candidates can be validated

## Workstreams

1. Split-Protocol-Agent — fix subject-disjoint split
2. LOSO-Sweep-Agent — implement and run LOSO
3. Domain-Shift-Agent — deepen cross-subject diagnosis
4. NAS-Robustness-Agent — update NAS objective for cross-subject robustness
5. Firmware-Hardening-Agent — CNN1D production path verification
6. ESPDL-TestHealth-Agent — fix 7 ESP-DL test failures
7. CrossDataset-Prep-Agent — Phase 4.13 cross-dataset preparation

## Git

- Branch: `phase4.12-subject-disjoint-loso`
- Remote: `origin/phase4.12-subject-disjoint-loso`
- Do NOT push main
- Do NOT force push