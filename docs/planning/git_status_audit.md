# Git Status Audit

**Date**: 2026-04-27
**Working Directory**: /home/appuser/projects/swarm_research

---

## 1. Full Git Status Snapshot

### Untracked Files (`??`)

| Path | Description |
|------|-------------|
| `.claude/` | Claude Code internal state (settings, history, plugins, teams, tasks) |
| `.gitignore` | Project gitignore file |
| `AGENTS.md` | Agent instructions document |
| `Dockerfile` | Docker container definition |
| `docker-compose.yml` | Docker Compose orchestration |
| `docs/` | Planning and documentation directory |
| `esp32_firmware/` | ESP32 firmware project (CMakeLists.txt, config.h, esp32_firmware.ino.cpp, gateway_client.h, partitions.csv, sdkconfig.defaults) |
| `legacy/` | Empty directory (no contents) |
| `llms/` | External LLM model assets (Llama-2-7b, Llama-3.1-8B, Llama-3.2-1B/3B, Qwen2.5-0.5B/1.5B) |
| `swarm_firmware/` | ESP-IDF host sim + esp32s3 firmware |
| `swarm_sense/` | Active source code |
| `tests/` | Test code |
| `PLAN.md` | Execution plan |
| `README.md` | Project readme |
| `SPEC.md` | Project specification |

### Deleted Files (` D`) -- Already Staged for Deletion in Phase 1.5

| Path | Description |
|------|-------------|
| `argos_sim/CMakeLists.txt` | ARGoS build config |
| `argos_sim/configs/cbba_exp.argos` | ARGoS CBBA experiment config |
| `argos_sim/configs/voter_exp.argos` | ARGoS voter experiment config |
| `argos_sim/scripts/analyze_results.py` | ARGoS results analysis script |
| `argos_sim/scripts/run_experiments.py` | ARGoS experiment runner |
| `argos_sim/src/cbba_controller.cpp` | CBBA controller implementation |
| `argos_sim/src/cbba_controller.h` | CBBA controller header |
| `argos_sim/src/metrics_loop_func.cpp` | Metrics loop function |
| `argos_sim/src/metrics_loop_func.h` | Metrics loop function header |
| `argos_sim/src/voter_model_sfc.cpp` | Voter model SFC implementation |
| `argos_sim/src/voter_model_sfc.h` | Voter model SFC header |
| `integration_tests/README.md` | Integration tests readme |
| `integration_tests/paper_data/completion_rate_data.json` | Paper data |
| `integration_tests/paper_data/latency_stats_table.tex` | Paper data |
| `integration_tests/paper_data/message_complexity_data.json` | Paper data |
| `integration_tests/paper_data/message_complexity_table.tex` | Paper data |
| `integration_tests/paper_data/paper_data_summary.json` | Paper data summary |
| `integration_tests/paper_data_generator.py` | Paper data generator |
| `integration_tests/sim_to_real_validator.py` | Sim-to-real validator |
| `integration_tests/validation_report.json` | Validation report |

### Ignored Entries (`n  ` -- from `git status --ignored`)

Only non-`!!` entries (i.e., tracked-but-ignored or untracked-but-matched):

| Path | Ignored By Rule |
|------|----------------|
| `.env` | `.gitignore` line 68: `.env` |
| `.pytest_cache/` | `.gitignore` line 48: `.pytest_cache/` |
| `datasets/MHEALTH/MHEALTHDATASET/mHealth_subject{1-10}.log` | `*.log` (line 110) |
| `swarm_firmware/host_sim/build/` (entire subtree) | `.gitignore` line 100: `build/` |
| `swarm_firmware/esp32s3/` (some files) | Various `*.o`, `*.c` patterns |

### Key Observation: `datasets/` and `llms/` Top-Level dirs ARE NOT Ignored

Both `datasets/` and `llms/` appear as `??` (untracked) in git status, NOT as `!!` (ignored). This is a gap -- they need explicit entries in `.gitignore`.

---

## 2. Classification Table

### Bucket 1 -- SHOULD TRACK (Active Source / Docs)

| File | Reason |
|------|--------|
| `.gitignore` | Core project file -- MUST be tracked |
| `AGENTS.md` | Agent instructions -- active project governance |
| `PLAN.md` | Active execution plan aligned with SPEC.md |
| `README.md` | Project readme |
| `SPEC.md` | Project specification |
| `docs/` | All planning and documentation under docs/ |
| `swarm_sense/` | Active source code -- the primary project |
| `tests/` | All test code |

**Action**: All of these should be staged (`git add`).

---

### Bucket 2 -- SHOULD IGNORE (Generated Artifacts)

| File | Reason |
|------|--------|
| `.claude/` | Claude Code internal state -- auto-generated session data |
| `.pytest_cache/` | Already in `.gitignore` line 48 |
| `.env` | Environment variables (secrets) -- already correctly in `.gitignore` line 68 |
| `swarm_firmware/host_sim/build/` | ESP-IDF build artifacts -- already ignored by `build/` pattern |

**Action**: Already correctly ignored.

---

### Bucket 3 -- EXTERNAL READ-ONLY ASSETS (Must Never Track)

| File | Reason |
|------|--------|
| `datasets/` | External HAR corpora (MHEALTH, MotionSense, PAMAP2, UCI_HAR, USC_HAD, WISDM, ShareGPT_Vicuna) -- docker volume mount read-only data |
| `llms/` | External LLM model weights (Llama-2-7b, Llama-3.1-8B, Llama-3.2-1B/3B, Qwen2.5-0.5B/1.5B) -- large binary assets not part of the repo |

**CRITICAL GAP**: Neither `datasets/` nor `llms/` has an explicit ignore entry in `.gitignore`. They currently show as `??` (untracked) which means they would be staged if someone ran `git add .`. They MUST be added to `.gitignore`.

**Required fix to `.gitignore`**:
```
# External read-only data and model mounts
datasets/
llms/
```

---

### Bucket 4 -- DEFERRED / ARCHIVAL (Decision Required)

| File | Reason |
|------|--------|
| `esp32_firmware/` | Phase 4+ hardware targets. Contains CMakeLists.txt, config.h, esp32_firmware.ino.cpp, gateway_client.h, partitions.csv, sdkconfig.defaults. Not active in Phase 1-3. |
| `swarm_firmware/` | ESP-IDF host simulation and esp32s3 firmware. Contains esp32s3 component + host_sim build tree. Future reference, not active Phase 1-3. |
| `legacy/` | Empty directory at root. Could be used for historical snapshot but currently contains nothing. |
| `Dockerfile` | Infrastructure -- needed for reproducible environments but may not be actively developed |
| `docker-compose.yml` | Infrastructure -- needed for reproducible environments but may not be actively developed |

**Note on esp32_firmware/ and swarm_firmware/ ignore status**: Both appear as `??` (untracked) in git status. The `.gitignore` has no explicit rule for either directory. The ESP-IDF section only ignores `build/`, `sdkconfig`, `sdkconfig.old`, and `deps/`. Neither directory is currently being ignored.

---

### Bucket 5 -- EXPECTED DELETIONS (Already Staged)

| File | Phase |
|------|-------|
| `argos_sim/` (11 files) | Phase 1.5 deletion -- already staged as deleted |
| `integration_tests/` (10 files) | Phase 1.5 deletion -- already staged as deleted |

These are already correctly staged. Nothing to do.

---

## 3. Summary

### Files That Should Be Staged When Approved

```
git add .gitignore AGENTS.md PLAN.md README.md SPEC.md docs/ swarm_sense/ tests/
```

### Files That Must Remain Ignored Forever

- `.claude/` -- Claude Code session internals
- `.env` -- secrets/variables
- `.pytest_cache/` -- test artifacts
- `swarm_firmware/host_sim/build/` -- build artifacts (already covered)
- `datasets/` -- external HAR corpora (FIX NEEDED: add explicit entry to .gitignore)
- `llms/` -- external LLM weights (FIX NEEDED: add explicit entry to .gitignore)

### Files Requiring User Decision

| File | Question |
|------|----------|
| `esp32_firmware/` | Track (Phase 4+ active development) or keep untracked/ignored? |
| `swarm_firmware/` | Track (future reference) or keep untracked/ignored? |
| `legacy/` | Keep empty directory or delete? Convert to proper git subtree? |
| `Dockerfile` | Track (reproducible environments) or ignore? |
| `docker-compose.yml` | Track (reproducible environments) or ignore? |

### .gitignore Fixes Required

1. **CRITICAL**: Add `datasets/` and `llms/` to `.gitignore` explicitly. They are currently untracked and at risk of being accidentally staged.

2. **OPTIONAL**: Consider adding `esp32_firmware/` and `swarm_firmware/` if the decision is to keep them ignored.

### Items That Must Never Be Committed

- `.env` (secrets)
- `datasets/` (external data)
- `llms/` (external model weights)
- `.claude/` (session internals including history.jsonl which may contain sensitive data)
- Build artifacts from `swarm_firmware/host_sim/build/`
- Any `*.pyc`, `__pycache__/`, `.pytest_cache/`
- Results/outputs from `legacy/**/results/` and `legacy/**/paper_data/` (already in gitignore)

---

## 4. Answers to Critical Questions

### Q1: Should `config/local.yaml` be in .gitignore?

There is no `config/` directory at the root and no `local.yaml` file found. If it will be created for local overrides, it should be added to `.gitignore` as `config/local.yaml`. The `.gitignore` currently has no entry for this.

### Q2: Should `esp32_firmware/`, `edge_gateway/`, `swarm_firmware/` be tracked or ignored?

- `esp32_firmware/` and `swarm_firmware/`: Both appear as `??` (untracked). The user's own Bucket 4 classification says "DEFERRED / ARCHIVAL". RECOMMENDATION: Keep them untracked for now (don't git add). If Phase 4 development begins, track then.
- `edge_gateway/`: Does not appear in git status at all. Either it doesn't exist or is already properly ignored.

### Q3: Should `legacy/` be a proper git subtree or just untracked snapshot?

`legacy/` is currently an **empty directory** at the root (no files inside). The gitignore has rules for `legacy/**/results/` and `legacy/**/paper_data/` which would match if those subdirs existed. RECOMMENDATION: Leave it as an empty untracked directory for now; no action needed.

### Q4: Should Dockerfile/docker-compose.yml be tracked?

Both are infrastructure for reproducible environments. They are currently `??` (untracked). RECOMMENDATION: Track them if the project uses containerized development. They are small files with no secrets.

### Q5: Is `datasets/` and `llms/` correctly in .gitignore?

**NO**. Both appear as `??` (untracked) meaning they are NOT being ignored. They need explicit entries added to `.gitignore`:

```
datasets/
llms/
```
