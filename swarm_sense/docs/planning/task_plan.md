# Phase 2.35: Workflow + Config Hardening

## Goal
Establish config layer, config loading tool, and eliminate hardcoded paths before Phase 2.4.

## Current Phase
Phase 2.35 — COMPLETE

## Phases

### Phase 1: Skill Search + Parallel Setup ✅
- [x] Task A: Strict skill search — FOUND at AGENTS.md paths
- [x] Task B: Subagent/parallel workflow dispatch — 3 agents spawned and completed

### Phase 2: Config Layer ✅
- [x] Task C: config/project.example.yaml, .env.example, config/local.yaml, .gitignore

### Phase 3: Config Tool ✅
- [x] Task D: swarm_sense/config.py with load_config(), get_dataset_path(), get_artifacts_dir()
- [x] Task E: phase2_3_real_smoke.yaml and phase2_4_sweep.yaml migrated to env var pattern

### Phase 4: Phase 2.4 Plan ✅
- [x] Task F: docs/planning/phase2_4_plan.md + experiments/configs/phase2_4_sweep.yaml

### Phase 5: Testing ✅
- [x] Task G: test_config_resolution.py (17 tests), compileall PASSED, pytest 58/58

### Phase 6: Documentation ✅
- [x] Task H: README.md updated (config section, current phase), findings.md (skill search), progress.md (Phase 2.35 log), current_task.md (complete summary)

## Key Questions — Resolved
1. Config loading tool at `swarm_sense/config.py` ✅
2. datasets/ paths in config/project.example.yaml with env var placeholders ✅
3. Env vars: SWARM_SENSE_UCI_HAR_PATH, WISDM_PATH, PAMAP2_PATH, MHEALTH_PATH, ARTIFACTS_DIR, UCI_HAR_NPZ_PATH ✅

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Config layer uses ${ENV_VAR} placeholders with fallback_candidates | AGENTS.md specifies this pattern |
| datasets/ is read-only external asset dir | Phase 2.3 findings confirmed |
| Skill paths: superpowers at `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/` | Actual search confirmed |
| planning-with-files at `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/` | Actual search confirmed |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| Skills initially reported NOT FOUND | Re-ran strict find search — both FOUND |
| config.py created at wrong nested path `swarm_sense/swarm_sense/config.py` | Moved to `swarm_sense/config.py` |
| `local_path=None` not respected (Python `or` falsy evaluation) | Fixed with `_DEFAULT_LOCAL_PATH` sentinel |
| Stale `swarm_sense/swarm_sense/` directory | Cleaned up |

## Next
Phase 2.4: Real-data profiling sweep (36 combinations: 3 models × 3 representations × 4 bit budgets)
