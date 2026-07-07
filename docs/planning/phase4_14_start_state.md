# Phase 4.14 Start State

**Branch:** `phase4.14-designspace-costmodel`
**Created from:** `phase4.13-real-sensor-loso-hardening` (HEAD: `ced510f`)
**Date:** 2026-05-03
**Training Python:** `/opt/conda/bin/python`
**ESP-IDF:** `source ~/esp/esp-idf/export.sh` (subshell only, not for training)
**Data Root:** `/home/appuser/projects/datasets`

---

## Phase 4.13 Summary (source: ced510f)

| Workstream | Result |
|------------|--------|
| UART Injection | `swarmsense_sensor_input` component + `autorole_uart_injector.py` + runbook |
| Full LOSO (4-fold, 2-model, 3-epoch) | CNN1D_SMALL mean_val_f1=0.6144; dscnn=0.6304 |
| MHEALTH | CNN1D test_f1=0.9782 on held-out subject 9 |
| Robust NAS | Updated `robust_nas_scoring.py` with LOSO integration |
| Test Health | 24 Phase 4.13 tests pass; 85 legacy tests pass |

## Phase 4.14 Core Goal

**Stop doing tiny pilots. Run real design-space mapping.**

## Phase 4.14 Workstreams

1. **Experiment-Orchestrator-Agent** — Build job matrix / experiment runner infrastructure
2. **Design-Space-Agent** — Generate 300-500 candidate design space
3. **Fast-Proxy-Training-Agent** — Broad proxy training across top candidates
4. **LOSO-Robust-Training-Agent** — Deep LOSO evaluation for top-20 candidates
5. **Cost-Model-Agent** — Fit cost/accuracy/robustness models + Pareto frontier
6. **Firmware-UART-Hardening-Agent** — UART injection readiness for Windows board
7. **MHEALTH-CrossDataset-Agent** — Expanded MHEALTH cross-dataset evidence
8. **TestHealth-Docs-Agent** — Test suite monitoring and docs

## Model Decision

- **CNN1D_SMALL_INT8**: production default (38,615 us, 64KB, LOSO mean val ~0.61)
- **dscnn_memsafe_tiny_stride4**: competitive on val F1 (~0.63) but 2.2x slower latency
- **No new board-test candidates** — need full design-space mapping before next board session

## Known Board Latency Facts

| Candidate | Latency (us) | Arena | Status |
|-----------|-------------|-------|--------|
| CNN1D_SMALL_INT8 | 38,615 | 64KB | Production default |
| CNN1D_TINY_INT8 | 38,619 | 64KB | Baseline |
| dscnn_memsafe_tiny_stride4_INT8 | 85,904 | 64KB | Competitive on val F1 |
| dscnn_memsafe_micro_INT8 | 98,919 | 64KB | Slow |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128KB | Too slow |

## Phase 4.14 Priority

1. Build orchestrator infrastructure first (enables everything else)
2. Generate large design space (300-500 candidates)
3. Run proxy training on 80-120 candidates
4. Run robust LOSO on top 20
5. Fit cost model and generate Pareto frontier
6. Produce next board-test candidates (if any)

## Git

- Branch: `phase4.14-designspace-costmodel`
- Do NOT push main
- Do NOT force push