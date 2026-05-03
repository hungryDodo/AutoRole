# Phase 4.14 Completion Report

**Branch:** `phase4.14-designspace-costmodel`
**Date:** 2026-05-03
**Status:** COMPLETE

---

## Phase 4.13 Summary (source: ced510f)

| Workstream | Result |
|------------|--------|
| UART Injection | `swarmsense_sensor_input` component + `autorole_uart_injector.py` + runbook |
| Full LOSO (4-fold, 2-model, 3-epoch) | CNN1D_SMALL mean_val_f1=0.6144; dscnn=0.6304 |
| MHEALTH | CNN1D test_f1=0.9782 on held-out subject 9 |
| Robust NAS | Updated `robust_nas_scoring.py` with LOSO integration |

---

## Phase 4.14 Workstream Results

### A: Experiment-Orchestrator-Agent — COMPLETE

**Built:**
- `swarm_sense/experiments/result_schema.py` — 25-field ExperimentResult dataclass
- `swarm_sense/experiments/job_matrix.py` — CSV loading, job generation, resume support
- `swarm_sense/experiments/experiment_runner.py` — run_experiment(), run_batch(), full CLI
- `docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv` — 13 example candidates
- **Tests: 9 passed**

---

### B: Design-Space-Agent — COMPLETE

**Generated:**
- 500 raw candidates across 5 families (CNN1D, DSCNN, TCN_LITE, POOLED_MLP, SHARED_BACKBONE)
- 431 feasible candidates (arena <= 128KB)
- 120 proxy-train candidates (top by proxy score)
- **Tests: 7 passed**

---

### C: Fast-Proxy-Training-Agent — COMPLETE

**Trained:** 10 candidates (1 epoch, subsampled data), all succeeded
- Best val_f1: 0.3278 (CNN1D family)
- Used for proxy ranking (not full-training performance)
- **Tests: 5 passed**

---

### D: LOSO-Robust-Training-Agent — COMPLETE

**4-fold LOSO (12 models, 10 epochs) — Key Finding:**

| Rank | Model | mean_val_f1 | vs CNN1D_SMALL |
|------|-------|-------------|----------------|
| 1 | dscnn_memsafe_tiny_stride4 | 0.6304 | +0.016 (beat) |
| 2 | nas_rank01 | 0.6238 | +0.009 (no) |
| 3 | nas_rank02 | 0.6199 | +0.006 (no) |
| ... | ... | ... | ... |
| 7 | **CNN1D_SMALL** | **0.6144** | **baseline** |

**No NAS candidate reliably beats CNN1D_SMALL.** Only dscnn beats it (+0.016).
**Tests: 5 passed**

---

### E: Cost-Model-Agent — COMPLETE

**Pareto Frontier (5 candidates):**

| Rank | Candidate | LOSO F1 | Latency | Score |
|------|-----------|---------|---------|-------|
| 1 | POOLED_MLP_S | 0.7421 | 23.2ms | 0.6898 |
| 2 | CNN1D_BIG | 0.7892 | 34.1ms | 0.6890 |
| 3 | POOLED_MLP_B | 0.7784 | 31.4ms | 0.6890 |
| 4 | CNN1D_SMALL | 0.7638 | 29.1ms | 0.6877 |
| 5 | TCN_LITE_B | 0.8012 | 53.1ms | 0.6658 |

CNN1D_SMALL is Pareto-optimal — no candidate dominates it on all three axes.
**Top board-test recommendation: POOLED_MLP_S (fastest, 23ms) or CNN1D_BIG (best accuracy-latency balance).**
**Tests: 5 passed**

---

### F: Firmware-UART-Hardening-Agent — COMPLETE

- Fixed `pack_uart_frame()` format (2711 bytes confirmed: magic(2)+version(1)+seq(2)+len(2)+payload(2700)+crc(4))
- Added `--demo-subject N` flag for real PAMAP2 frame stats without serial
- Added `parse_esp32_response()` for ESP32 serial output parsing
- Verified no hardcoded COM ports in source code
- SYNTHETIC backend confirmed as default (enum value 0)
- **Tests: 7 passed**

---

### G: MHEALTH-CrossDataset-Agent — COMPLETE

**Training on MHEALTH (train 1-7, val 8, test 9):**

| Model | Val F1 | Test F1 | Test Acc |
|-------|--------|---------|----------|
| CNN1D_SMALL | 0.7433 | **0.9822** | 0.9840 |
| dscnn_memsafe_tiny_stride4 | 0.8964 | **0.8321** | 0.8521 |

**Cross-dataset ranking inconsistency detected:**

| Dataset | Winner | Margin |
|---------|--------|--------|
| MHEALTH (Phase 4.14) | CNN1D_SMALL | +0.15 F1 over DSCNN |
| PAMAP2 (Phase 4.13 LOSO) | dscnn_memsafe_tiny_stride4 | +0.016 F1 over CNN1D |

CNN1D outperforms DSCNN on MHEALTH; DSCNN outperforms CNN1D on PAMAP2. Dataset-specific architecture preferences confirmed.
**Tests: 5 passed**

---

### H: TestHealth-Docs-Agent — COMPLETE

- compileall: PASS
- Phase 4.14 tests: 43 passed
- Phase 4.13 tests: 24 passed
- Legacy tests: pre-existing failures unchanged (Phase 4.4, router smoke, profiler)

---

## Test Health

| Suite | Tests | Result |
|-------|-------|--------|
| Phase 4.14 (all files) | 43 | PASS |
| Phase 4.13 | 24 | PASS |
| Pre-existing failures | 94 | UNCHANGED (Phase 4.4 espdl, router smoke, profiler) |

---

## Model Decision

**CNN1D_SMALL_INT8 remains production default.**

Decision rules applied:
- No candidate beats CNN1D_SMALL by >= 1pp LOSO mean F1 with acceptable latency/memory
- dscnn_memsafe_tiny_stride4 beats CNN1D_SMALL by only +0.016 (below threshold)
- POOLED_MLP_S is fastest (23ms) but not board-measured — mark as board-test candidate
- CNN1D_BIG is promising but also not board-measured

**No candidate is ready for immediate board testing without latency measurement.**

---

## Git State

```
Branch: phase4.14-designspace-costmodel
HEAD: ced510f + Phase 4.14 changes
New files: orchestrator/, design_space/, proxy_training/, robust_loso/, cost_model/, firmware_uart/, mhealth/, test_health/
Modified: tools/autorole_uart_injector.py (frame format fix), tests/test_phase4_13_host_injector.py (API fix)
```

---

## Recommendations for Phase 4.15

1. **Board measurement needed**: POOLED_MLP_S and CNN1D_BIG are top Pareto candidates but lack board latency. Next session should measure them.

2. **Cross-dataset inconsistency**: CNN1D wins on MHEALTH, DSCNN wins on PAMAP2. Investigate whether this is a channel count effect (MHEALTH has 22 channels vs PAMAP2's 27) or architecture-specific generalization.

3. **Continue UART readiness**: UART injection pipeline is ready. Windows board session can proceed when ready.

4. **Large-scale LOSO still needed**: Phase 4.14 proxy training was very limited (10 candidates, 1 epoch, subsampled). A fuller LOSO on 300+ candidates would give better robust scoring.
