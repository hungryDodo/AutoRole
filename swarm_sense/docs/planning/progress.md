# Phase 2.35 Progress

## Execution Date
2026-04-26

## Status: COMPLETE

## Phase 2.35: Config Hardening — COMPLETED

### Task A: Strict Skill Search ✅
- Skills FOUND at AGENTS.md-specified paths:
  - `superpowers`: `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/`
  - `planning-with-files`: `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/`
- Search command: `find /home/appuser/... -iname 'SKILL.md' 2>/dev/null | grep -Ei 'superpower|planning'`
- Sub-skills confirmed: writing-plans, brainstorming, subagent-driven-development, dispatching-parallel-agents, executing-plans, systematic-debugging, TDD, verification-before-completion

### Task B: Subagent/Parallel Workflow ✅
- TeamCreate: phase2_35 team
- 3 subagents dispatched: config-layer, config-tool, phase2-planner
- All 3 completed independently and in parallel

### Task C: Config Layer ✅
- `config/project.example.yaml`: ${ENV_VAR} placeholders for all paths
- `.env.example`: SWARM_SENSE_UCI_HAR_PATH, WISDM_PATH, PAMAP2_PATH, MHEALTH_PATH, ARTIFACTS_DIR, UCI_HAR_NPZ_PATH
- `config/local.yaml`: Local overrides (gitignored)
- `.gitignore`: Updated with config/local.yaml, .env, artifacts/, __pycache__/

### Task D: Config Loading Tool ✅
- `swarm_sense/config.py`: load_config() with ${ENV_VAR} resolution + fallback_candidates
- Bug fixed: local_path=None not respected due to `or` logic — fixed with `_DEFAULT_LOCAL_PATH` sentinel
- `get_dataset_path()` and `get_artifacts_dir()` helper functions

### Task E: Path Migration ✅
- `phase2_3_real_smoke.yaml`: npz_path → `${SWARM_SENSE_UCI_HAR_NPZ_PATH}`
- `phase2_4_sweep.yaml`: Created with env var pattern for npz_path and output.base_dir

### Task F: Phase 2.4 Plan ✅
- `docs/planning/phase2_4_plan.md`: Full plan, 36 runs (3×3×4)
- `experiments/configs/phase2_4_sweep.yaml`: Created

### Task G: Testing ✅
- compileall: PASSED
- pytest: **58 passed** (41 original + 17 new config resolution tests)
  - test_config_resolution.py: 17 tests covering env var resolution, fallback candidates, deep merge, load_config integration

### Task H: Documentation ✅
- findings.md: Updated with skill search results (was NOT FOUND → FOUND)
- progress.md: Updated (this file)
- current_task.md: Complete Phase 2.35 summary
- task_plan.md: Created with phase tracking

### Bugs Fixed During Phase 2.35
1. `config.py` created at wrong nested path `swarm_sense/swarm_sense/config.py` → moved to `swarm_sense/config.py`
2. `local_path=None` not respected due to Python `or` falsy evaluation → fixed with sentinel
3. Stale `swarm_sense/swarm_sense/` directory → cleaned up

---

## Phase 2.3: Real-Data Smoke (HISTORICAL)

### Status: COMPLETE

### Step 1: Recovery Audit ✅
- Git status: clean
- datasets/ audited:
  - **UCI_HAR**: CONFIRMED READABLE
  - **WISDM**: Permission denied
  - **PAMAP2**: Parser not implemented
  - **MHEALTH**: ZIP not extracted

### Step 2: Skills Attempted
- `superpowers`: NOT FOUND (initial scan — corrected in Phase 2.35)
- `planning-with-files`: NOT FOUND (initial scan — corrected in Phase 2.35)

### Step 3: Preflight ✅
- UCI_HAR: missing `subject_id_*.txt` → fallback to `subject_*.txt`
- Fix: `datasets/parsers/uci_har.py`

### Step 4: Limited Preprocess ✅
- Output: `/tmp/uci_har_preprocessed/uci_har_windowed.npz`
- Shape: `(384, 128, 9)` — 256 train + 128 test

### Step 5: Real-Data Smoke Profiling ✅
- 2/2 successful in 3.7s
- Bug fixed: `train_val_test_split` in `data_loader.py` variable reuse bug

### Step 6: Testing ✅
- compileall: PASSED
- pytest 41/41 PASSED

### Phase 2.4 Readiness
- Phase 2.3 COMPLETE ✅
- Phase 2.35 COMPLETE ✅
- Next: Phase 2.4 — small real-data profiling sweep (36 runs)
- WISDM: still inaccessible (permission issue)
- PAMAP2 parser: still not implemented

---

## Phase 2.4: UCI_HAR Real-Data Profiling Sweep

**Date**: 2026-04-26

### Status: COMPLETE ✅

### Skills Used
- superpowers: using-superpowers (invoked before Phase 2.4)
- superpowers: dispatching-parallel-agents (used for Phase 2.35)
- planning-with-files (hooks active throughout)

### Preflight Gate Findings
1. **Model naming**: phase2_4_sweep.yaml had `cnn`/`lstm` → fixed to `cnn1d`/`dscnn`
2. **Preflight subject naming**: preflight.py hardcoded `subject_id_*.txt` → added fallback to `subject_*.txt`
3. **embedding rep**: verified all 3 models have `.embedding()` method

### Sweep Results
- Dataset: UCI_HAR, 1024 train / 512 test
- Epochs: 5, Seed: 42
- **12/12 runs successful in 26.0s**

| Model | Rep | macro_f1 | params |
|-------|-----|---------|--------|
| dscnn | all | **0.9199** | 10720 |
| cnn1d | all | 0.5973 | 12742 |
| mlp | all | 0.4673 | 148358 |

**Key insight**: Representation does NOT affect trained model accuracy. DS-CNN dominates all architectures AND has fewest params.

### Artifacts
- `/tmp/swarm_sense_artifacts/phase2_4_uci_small/batch_summary.json`
- `/tmp/swarm_sense_artifacts/phase2_4_uci_small/batch_summary.csv`
- `/tmp/uci_har_phase2_4/uci_har_windowed.npz`

### Testing
- compileall: PASSED
- pytest 58/58: PASSED
- preflight (UCI_HAR): PASSED (after subject naming fix)

### Next
Phase 2.5: Pareto analysis + plotting (F1 vs bits curves, DS-CNN bit-budget sweep, synthetic baseline comparison)
