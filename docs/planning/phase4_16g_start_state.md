# Phase 4.16g Start State

**Branch:** `phase4.16g-integrate-int8-uart`
**Created from:** `origin/phase4.16e2-windows-uart-reconcile` (HEAD: `b457a1a`)
**Date:** 2026-05-04

---

## Base Branch Results

### Windows Phase 4.16e2 (origin/phase4.16e2-windows-uart-reconcile)
- **HEAD:** `b457a1a`
- Float32 board invoke PASS:
  - schema PASS
  - AllocateTensors PASS
  - Invoke PASS
  - invoke_us = 49,096 µs
  - arena = 64KB
- UART injector restored (float32 dry-run: 10,812 bytes, int8 dry-run: 2,712 bytes)
- UART real serial not tested (firmware lacks UART RX)
- 1MB partition 0% free; 3MB partition CSV needs fix

### Server Phase 4.16f (origin/phase4.16f-int8-conv1d-remediation)
- **HEAD:** `1f84cc8`
- 3 viable INT8 routes found
- **Recommended: R3 (TF 2.15.1 isolated venv)**
  - `model.tflite.int8` = 17,296 B
  - `model_data.cc.int8` = 92,228 B
  - `metadata.int8.json` = trained=true
  - Original CNN1D_SMALL architecture [1,100,27]
  - No firmware reshape required

---

## Integration Objectives

1. **INT8 artifact integration** — put TF2.15.1 INT8 artifact in canonical firmware path
2. **UART RX firmware** — port/implement firmware UART RX support
3. **Partition headroom** — fix 3MB partition CSV
4. **Model selection clarity** — CNN1D_SMALL_PAMAP2_FLOAT32 vs CNN1D_SMALL_PAMAP2_INT8_TF215
5. **Host injector contract** — document exact UART frame contract
6. **Validation tests** — run Phase 4.16d/e/f/g test suites
7. **Phase 4.16h runbook** — document Windows board test steps

---

## Branch Setup

```bash
git checkout -B phase4.16g-integrate-int8-uart origin/phase4.16e2-windows-uart-reconcile
git push -u origin phase4.16g-integrate-int8-uart
```

---

## Forbidden Paths

- `/home/appuser/projects/datasets`
- `/home/appuser/projects/swarm_research`
- `/home/appuser/projects/SwarmSense_clean`

## Allowed Paths

- `/home/appuser/projects/AutoRole`

## Git Rules

1. Do NOT push to `main`
2. Only push to `origin/phase4.16g-integrate-int8-uart`
3. Do NOT force push

---

## Phase 4.16h GO/NO-GO Decision

Will be determined after all 7 subagents complete.

- **GO** if: INT8 artifact valid + UART RX integrated + partition CSV valid + model names clear + injector contract matches
- **NO-GO** if: UART RX missing (Phase 4.16h = Float32 fallback only)
- **No board claims** until Windows test confirms