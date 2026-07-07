# Phase 4.13 Start State

**Branch:** `phase4.13-real-sensor-loso-hardening`
**Created from:** `phase4.12-subject-disjoint-loso` (HEAD: `26b9660`)
**Date:** 2026-05-03
**Training Python:** `/opt/conda/bin/python`
**ESP-IDF:** `source ~/esp/esp-idf/export.sh` (subshell only, not for training)
**Data Root:** `/home/appuser/projects/datasets`

---

## Phase 4.12 Summary (source: 26b9660)

| Workstream | Result |
|------------|--------|
| Split Protocol | Train(101-106)/Val(107)/Test(108) strictly disjoint |
| LOSO Pilot | CNN1D_SMALL Val=0.8845, Test=0.3899; dscnn Val=0.8869, Test=0.3334 |
| Domain Shift | Subject 108 NOT atypical; JS divergence 1.55 |
| ESP-DL | 13/13 pass (was 7 failures) |
| Firmware | CNN1D path clean, no hardcoded COM ports |
| CrossDataset | MHEALTH ready, USC-HAD blocked (scipy unavailable) |

## Phase 4.13 Workstreams

1. **UART-Injection-Firmware-Agent** — Prepare ESP32 to receive real sensor windows via UART
2. **Host-Injector-Agent** — Create host-side tool to send PAMAP2 windows over serial
3. **Full-LOSO-Agent** — Run fuller LOSO (more folds vs 2-fold pilot)
4. **MHEALTH-CrossDataset-Agent** — MHEALTH cross-dataset validation
5. **RobustNAS-Agent** — Robust NAS scoring with LOSO feedback
6. **Production-Runbook-Agent** — Windows board session runbook for UART injection
7. **TestHealth-Agent** — Keep test health clean

## Model Decision

- **CNN1D_SMALL_INT8**: production default (38,615 us, 64KB, LOSO Test F1 ~0.39)
- **dscnn_tiny_stride4**: dominated under LOSO (0.3334 vs CNN1D's 0.3899)
- **No new board-test candidates** — cross-subject generalization is the hard problem

## Phase 4.13 Priority

Do NOT blindly board-test new NAS candidates. Instead:
1. Prepare real sensor/UART injection for CNN1D production default
2. Run fuller LOSO evidence on server
3. Prepare MHEALTH cross-dataset validation
4. Harden firmware and documentation for next Windows board session

## Git

- Branch: `phase4.13-real-sensor-loso-hardening`
- Do NOT push main
- Do NOT force push