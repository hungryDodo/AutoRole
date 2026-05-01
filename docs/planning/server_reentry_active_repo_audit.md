# server_reentry_active_repo_audit.md

**Audit date**: 2026-04-30
**Repository**: /home/appuser/AutoRole

---

## 1. Current Branch and Remote

| Item | Value |
|------|-------|
| Current branch | `swarmsense-har-mainline` |
| Remote | (none listed) |

---

## 2. Git Status

**Status**: NOT clean. There are 4 modified staged files and multiple untracked items.

**Staged (modified)**:
- `M docs/planning/phase2_18_results.md`
- `M docs/planning/phase2_18c_results.md`
- `M docs/planning/phase2_18d_results.md`

**Untracked** (20 new files/dirs):
- `.claude/`
- `Dockerfile`
- `docker-compose.yml`
- `docs/planning/github_clean_export_worklog.md`
- `docs/planning/phase2_18d_router_failure_analysis.py`
- `docs/planning/source_firmware_relationship_audit.md`
- `esp32_firmware/` (directory with 5 files)
- `experiments/`
- `legacy/`
- `swarm_firmware/`
- `swarm_sense/datasets/` (directory with multiple new files)
- `swarm_sense/export/router/host_multinode/multinode_smoke/`

**Observation**: This repo has staged docs changes from the Phase 2.18 series and many untracked items that appear to be from an ESP32 firmware export or new project structure. The repo is in a partially-transitioned state.

---

## 3. Commit History Summary

Recent log shows HEAD at `6625bbc` with message `docs: add advisor stage progress report`.

**Phase history** (most recent first):
- **Phase 3.9**: Simplified LED semantics + multi-rate ESP-NOW profiling (in progress)
- **Phase 3.8c**: LED palette refactor (COMPLETED)
- **Phase 3.8b**: Role selection ergonomics + Phase 3.8 result consolidation (COMPLETED)
- **Phase 3.8**: Board-side profiling closure + GitHub sync preparation (COMPLETED)
- **Phase 3.7**: Mock transport and ESP-IDF task pipeline smoke (COMPLETED)
- **Phase 3.6**: Model export contract + TFLM integration plan (COMPLETED)
- **Phase 3.5**: ESP-IDF build verification + Phase 3.4 checkpoint (COMPLETED)
- **Phase 3.4**: ESP-IDF router component + host multi-node smoke (COMPLETED)
- **Phase 3.3**: DS-CNN model export + host inference smoke + swarmsense_model stub (COMPLETED)
- **Phase 3.2**: ESP-IDF router component + host multi-node smoke (COMPLETED)
- **Phase 3.1**: Host C smoke test + spec correction + export validation CLI (COMPLETED)
- **Phase 3.0**: margin_router_v2_t0.3 ESP32-S3 router export readiness (COMPLETED)
- **Phase 2.18f**: MHEALTH label column bug fix and corrected 3-seed router validation (COMPLETED)
- **Phase 2.18e**: MHEALTH label column bug fix + class-balanced router validation (COMPLETED)
- **Phase 2.18d**: MHEALTH router failure diagnosis + hygiene (COMPLETED)
- **Phase 2.18c**: MHEALTH sampling audit + multi-subject router validation (COMPLETED)
- **Phase 2.18b**: MHEALTH router validation -- fixes + pilot results (COMPLETED)
- **Phase 2.18**: MHEALTH parser + cross-dataset validation setup (COMPLETED)
- **Phase 2.17**: Router zoo + learned specialists (COMPLETED)
- **Phase 2.16**: Router stability + role interpretability (COMPLETED)
- **Phase 2.15**: Specialist routing -- pure node selection without fusion (COMPLETED)
- **Phase 2.14**: Selective communication + specialist routing (COMPLETED)
- **Phase 2.13**: Logit-preserving consensus + self-residual mixing (COMPLETED)
- **Phase 2.12b**: Role-aware consensus + policy sensitivity analysis (COMPLETED)
- **Phase 2.12**: Role-aware consensus implementation + bug fix (COMPLETED)
- **Phase 2.11c**: PAMAP2 B/R rerun with fixed gossip simulator (COMPLETED)
- **Phase 2.11b**: Three bugs fixed in gossip simulator (COMPLETED)
- **Phase 2.11**: INVALIDATED
- **Phase 2.10**: PAMAP2 stable multi-node RD sweep (COMPLETED)
- **Phase 2.9**: PAMAP2 multi-node RD pilot + critical bug fixes (COMPLETED)

---

## 4. Top-Level Directory Structure

```
./
├── .claude/               (CLAUDE.md / session metadata)
├── .pytest_cache/
├── datasets/              (HAR datasets: MHEALTH, PAMAP2, UCI_HAR, MotionSense, WISDM, USC_HAD)
├── datasets/alpaca_eval/
├── datasets/gsm8k/
├── datasets/humaneval/
├── datasets/mmlu/
├── datasets/wikitext_2/
├── docs/
│   ├── archive/           (briefings, exploration)
│   ├── planning/          (all phase results, worklogs, audits)
│   └── reports/
├── edge_gateway/          (configs, src, tests)
├── esp32_firmware/        (new/untracked - separate from firmware/)
├── experiments/           (new/untracked)
├── firmware/              (esp32s3_swarmsense/ with components/)
│   └── esp32s3_swarmsense/
│       ├── build/
│       ├── components/    (swarmsense_model, swarmsense_protocol, swarmsense_router, swarmsense_status_led, swarmsense_transport)
│       └── main/
├── legacy/
│   ├── integration_tests/
│   └── python_sim/
├── llms/                  (multiple LLM model directories)
├── swarm_firmware/        (new/untracked)
├── swarm_sense/           (main Python package)
│   ├── config/
│   ├── datasets/          (parsers: pamap2, uci_har, wisdm)
│   ├── docs/
│   ├── experiments/
│   ├── export/
│   ├── firmware/          (esp32s3, host_sim subdirs)
│   ├── models/            (cnn1d, dscnn, mlp, tcn, tinyhar_like)
│   ├── protocols/          (gossip, messages, quantization, role_policy)
│   └── tools/              (export_tflite, profiling, report)
├── tests/
```

**Total file count**: ~8460 files (including some permission-denied dirs)

---

## 5. Firmware/Components — New Components Since Clean Export

**Components present** (under `firmware/esp32s3_swarmsense/components/`):

| Component | Status |
|-----------|--------|
| `swarmsense_model` | present |
| `swarmsense_protocol` | present |
| `swarmsense_router` | present |
| `swarmsense_status_led` | present |
| `swarmsense_transport` | present |

**File count**: 18 files across all components.

**Assessment**: These 5 components (`swarmsense_model`, `swarmsense_protocol`, `swarmsense_router`, `swarmsense_status_led`, `swarmsense_transport`) form the established firmware stack. No new components have been added since the clean export state.

There is also a new untracked `esp32_firmware/` directory (separate from `firmware/`) containing its own `CMakeLists.txt`, `main/` files, `partitions.csv`, `sdkconfig.defaults` — this appears to be a separate/forked ESP32 project that is not yet integrated.

---

## 6. README Assessment

README (`/home/appuser/AutoRole/README.md`) header states:

```
Current phase: Phase 3.8b (Role Selection Ergonomics + Phase 3.8 Result Consolidation).
```

**Finding**: README is OUT OF DATE. Current active work is Phase 3.9 (per `current_task.md` and `progress.md`), not Phase 3.8b. The README was not updated when Phase 3.8c and Phase 3.9 started.

---

## 7. current_task / progress / findings Existence

| File | Exists | Last Updated | Notes |
|------|--------|--------------|-------|
| `docs/planning/current_task.md` | YES | 2026-05-01 | Phase 3.9b COMPLETED; lists all phases 0 through 3.9 with status |
| `docs/planning/progress.md` | YES | 2026-05-01 | Phase 3.8c COMPLETED; Phase 3.9 IN PROGRESS |
| `docs/planning/findings.md` | YES | 2026-05-01 | 50822 bytes, active document |

All three planning files exist and are current as of 2026-05-01.

---

## 8. Overall Assessment — Readiness for Server-Side Development

### Verdict: NOT READY (needs pre-entry cleanup)

### Rationale

1. **Dirty git state**: 4 staged docs changes (Phase 2.18 results docs) and ~20 untracked items including new directories (`esp32_firmware/`, `experiments/`, `swarm_firmware/`, `swarm_sense/datasets/`). Committing or pulling with this state risks conflicts or losing work.

2. **Untracked ESP32 firmware fork**: The `esp32_firmware/` directory at repo root (with its own `CMakeLists.txt`, `main/`, `sdkconfig.defaults`) appears to be a separate firmware project that was dropped into the repo root without being integrated. It should either be moved under `firmware/`, added to `.gitignore`, or removed.

3. **Untracked swarm_sense/datasets**: New Python dataset code (`parsers/pamap2.py`, `parsers/uci_har.py`, `parsers/wisdm.py`, `download.py`, `registry.py`, etc.) is untracked. If this is meant to be part of the project, it should be committed. If not, it should be ignored.

4. **README out of sync**: States Phase 3.8b but work is on Phase 3.9. This will confuse anyone re-entering the repo.

5. **No remote configured**: `git remote -v` returns empty, meaning this repo cannot push or pull. Server-side development would require setting up a remote first.

6. **Planning files are healthy**: `current_task.md`, `progress.md`, and `findings.md` all exist and are up-to-date (2026-05-01). This is the one positive indicator.

### Recommended Actions Before Server-Side Development

1. Stage and commit or discard the Phase 2.18 docs changes
2. Decide what to do with untracked `esp32_firmware/`, `experiments/`, `swarm_firmware/`, `swarm_sense/datasets/` — commit or `.gitignore`
3. Set up git remote if pushing is needed
4. Update README.md to reflect Phase 3.9
5. Create a clean work branch (e.g., `server-dev`) off `mainline` once cleanup is done
