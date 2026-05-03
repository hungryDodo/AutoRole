# Branch Cleanup Audit - AutoRole

**Repository**: git@github.com:hungryDodo/AutoRole.git
**Audit Date**: 2026-05-03
**Current Branch**: swarmsense-har-mainline (in /home/appuser/projects/swarm_research, NOT in AutoRole)

---

## 1. Main Branch HEAD

```
origin/main: f4d5d2f
Message: fix: add Phase 4.4-v3c INT8 model_data + role_protocol encode/decode
```

---

## 2. Branch Inventory

| Branch | Type | Tracking | HEAD Commit | Ahead of main | Merged into main? | Recommendation |
|--------|------|----------|-------------|---------------|-------------------|----------------|
| `main` | local | origin/main | f4d5d2f | - | - | KEEP_ACTIVE |
| `nightly/phase4.7-autonomy` | local | origin/nightly/phase4.7-autonomy | f4d43f3 | 15 commits | No | DELETE_STALE |
| `phase4.4-v3d-server-memsafe` | local | (none) | e9896b4 | 3 commits | No | DELETE_STALE |
| `phase4.5-reconcile` | local | (none) | 22e4362 | 9 commits | No | DELETE_STALE |
| `phase4.7b-review-validation` | local | origin/nightly/phase4.7-autonomy (ahead 1) | 23f8be4 | 16 commits | No | MERGE |
| `origin/phase4.4-v3d-server-memsafe` | remote | - | e9896b4 | 3 commits | No | DELETE_STALE |
| `origin/phase4.5-windows-int8-board` | remote | - | 3365401 | 1 commit | No | ALREADY_MERGED_DELETE |
| `origin/phase4.5-reconcile` | remote | - | 22e4362 | 9 commits | No | DELETE_STALE |
| `origin/phase4.6-windows-memsafe-board` | remote | - | 104a3f8 | 10 commits | No | DELETE_STALE |
| `origin/nightly/phase4.7-autonomy` | remote | - | f4d43f3 | 15 commits | No | DELETE_STALE |
| `origin/phase4.7b-review-validation` | remote | - | 23f8be4 | 16 commits | No | MERGE |

---

## 3. Git Commands and Output

### Current git status
```
 M docs/planning/phase4_6_runtime_profile_observations.csv
 M docs/planning/phase4_7_candidate_selection.md
?? phase4_7b_accuracy_validation.py
```

### Fetch and prune
```
(fetch completed, no new remote branches)
```

### Main HEAD
```
f4d5d2f fix: add Phase 4.4-v3c INT8 model_data + role_protocol encode/decode
```

### All branches (local + remote)
```
  main
  nightly/phase4.7-autonomy
  phase4.4-v3d-server-memsafe
  phase4.5-reconcile
* phase4.7b-review-validation
  remotes/origin/HEAD -> origin/main
  remotes/origin/main
  remotes/origin/nightly/phase4.7-autonomy
  remotes/origin/phase4.4-v3d-server-memsafe
  remotes/origin/phase4.5-reconcile
  remotes/origin/phase4.5-windows-int8-board
  remotes/origin/phase4.6-windows-memsafe-board
  remotes/origin/phase4.7b-review-validation
```

### Remote branch HEADs
```
origin/main: f4d5d2f fix: add Phase 4.4-v3c INT8 model_data + role_protocol encode/decode
origin/nightly/phase4.7-autonomy: f4d43f3 docs: Phase 4.7 nightly final summary — branch ready for human review
origin/phase4.4-v3d-server-memsafe: e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
origin/phase4.5-reconcile: 22e4362 docs: Phase 4.5 reconcile closure — add Phase 4.6 runbook, update planning docs
origin/phase4.5-windows-int8-board: 3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
origin/phase4.6-windows-memsafe-board: 104a3f8 test: profile memory-safe DS-CNN candidates on ESP32-S3 (Phase 4.6)
origin/phase4.7b-review-validation: 23f8be4 docs: Phase 4.7b review — accuracy audit, merge readiness, test health
```

### Merged into main
```
(none)
```

### NOT merged into main
```
origin/nightly/phase4.7-autonomy
origin/phase4.4-v3d-server-memsafe
origin/phase4.5-reconcile
origin/phase4.5-windows-int8-board
origin/phase4.6-windows-memsafe-board
origin/phase4.7b-review-validation
```

---

## 4. Branch Relationship Analysis

### Branch Ancestry Graph

```
main (f4d5d2f)
  |
  +-- phase4.4-v3d-server-memsafe (e9896b4) ----.
  |                                             |
  +-- phase4.5-windows-int8-board (3365401) --.  |
                                               |   (092b451 merge)
  +-- phase4.5-reconcile (22e4362) <-----------.'
  |        |
  |        +-- (absorbed by phase4.6 via merge)
  |
  +-- phase4.6-windows-memsafe-board (104a3f8)
           |
           +-- (merged into nightly)
                    |
                    +-- nightly/phase4.7-autonomy (f4d43f3)
                             |
                             +-- phase4.7b-review-validation (23f8be4) [ahead 1]
```

### Commit Difference Details

**origin/nightly/phase4.7-autonomy vs origin/main** (15 commits):
```
f4d43f3 docs: Phase 4.7 nightly final summary — branch ready for human review
af73eeb fix: Phase 4.7 Cycle 4 — path hardcoding fix + Pareto/candidate docs updated
76d14b6 docs: update nightly worklog — Cycle 3 complete, accuracy pilot + key findings
8cb45b0 feat: Phase 4.7 Cycle 3 — candidate YAML configs for next model batch
63df1ed docs: Phase 4.7 Cycle 2 — accuracy pilot results, test health, firmware review
39238b6 docs: Phase 4.6/4.7 Cycle 1 — board results reconcile, Pareto, NAS plan, literature
104a3f8 test: profile memory-safe DS-CNN candidates on ESP32-S3 (Phase 4.6)
22e4362 docs: Phase 4.5 reconcile closure — add Phase 4.6 runbook, update planning docs
20152d8 docs: Phase 4.5 reconcile git closure — pushed to origin/phase4.5-reconcile
99a3dbc docs: add Phase 4.5 reconcile docs — analyzer calibration, memsafe candidates, branch audit
092b451 Merge remote-tracking branch 'origin/phase4.5-windows-int8-board' into phase4.5-reconcile
749d115 Merge remote-tracking branch 'origin/phase4.4-v3d-server-memsafe' into phase4.5-reconcile
3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
5b22f1f fix: correct ESP-DL route from NO branch to parallel feasibility
2491b40 feat: add memory-safe DS-CNN candidates and ESP-DL parallel feasibility route (Phase 4.4-v3d)
```

**origin/phase4.7b-review-validation vs origin/main** (16 commits):
```
23f8be4 docs: Phase 4.7b review — accuracy audit, merge readiness, test health  <-- UNIQUE
[all commits from nightly/phase4.7-autonomy above]
```

**origin/phase4.6-windows-memsafe-board vs origin/main** (10 commits):
```
104a3f8 test: profile memory-safe DS-CNN candidates on ESP32-S3 (Phase 4.6)  <-- UNIQUE
22e4362 docs: Phase 4.5 reconcile closure — add Phase 4.6 runbook, update planning docs
20152d8 docs: Phase 4.5 reconcile git closure — pushed to origin/phase4.5-reconcile
99a3dbc docs: add Phase 4.5 reconcile docs — analyzer calibration, memsafe candidates, branch audit
092b451 Merge remote-tracking branch 'origin/phase4.5-windows-int8-board' into phase4.5-reconcile
749d115 Merge remote-tracking branch 'origin/phase4.4-v3d-server-memsafe' into phase4.5-reconcile
3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
5b22f1f fix: correct ESP-DL route from NO branch to parallel feasibility
2491b40 feat: add memory-safe DS-CNN candidates and ESP-DL parallel feasibility route (Phase 4.4-v3d)
```

**origin/phase4.5-reconcile vs origin/main** (9 commits):
```
22e4362 docs: Phase 4.5 reconcile closure — add Phase 4.6 runbook, update planning docs
20152d8 docs: Phase 4.5 reconcile git closure — pushed to origin/phase4.5-reconcile
99a3dbc docs: add Phase 4.5 reconcile docs — analyzer calibration, memsafe candidates, branch audit
092b451 Merge remote-tracking branch 'origin/phase4.5-windows-int8-board' into phase4.5-reconcile
749d115 Merge remote-tracking branch 'origin/phase4.4-v3d-server-memsafe' into phase4.5-reconcile
3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
5b22f1f fix: correct ESP-DL route from NO branch to parallel feasibility
2491b40 feat: add memory-safe DS-CNN candidates and ESP-DL parallel feasibility route (Phase 4.4-v3d)
```

**origin/phase4.5-windows-int8-board vs origin/main** (1 commit):
```
3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
```

**origin/phase4.4-v3d-server-memsafe vs origin/main** (3 commits):
```
e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
5b22f1f fix: correct ESP-DL route from NO branch to parallel feasibility
2491b40 feat: add memory-safe DS-CNN candidates and ESP-DL parallel feasibility route (Phase 4.4-v3d)
```

### Containment Analysis

| Branch A | Contains Branch B? | Evidence |
|----------|-------------------|----------|
| phase4.7b-review-validation | nightly/phase4.7-autonomy | phase4.7b has all of nightly's commits + 1 unique (23f8be4) |
| nightly/phase4.7-autonomy | phase4.6-windows-memsafe-board | nightly has all of phase4.6's commits + 5 more |
| phase4.6-windows-memsafe-board | phase4.5-reconcile | phase4.6 has all of reconcile's commits + 1 unique (104a3f8) |
| phase4.5-reconcile | phase4.4-v3d-server-memsafe | merge commit 749d115 |
| phase4.5-reconcile | phase4.5-windows-int8-board | merge commit 092b451 |

**Branches containing commit 3365401 (phase4.5-windows-int8-board HEAD):**
- origin/nightly/phase4.7-autonomy
- origin/phase4.5-reconcile
- origin/phase4.6-windows-memsafe-board
- origin/phase4.7b-review-validation

**Branches containing commit e9896b4 (phase4.4-v3d-server-memsafe HEAD):**
- origin/phase4.4-v3d-server-memsafe
- origin/phase4.5-reconcile
- origin/phase4.6-windows-memsafe-board
- origin/phase4.7b-review-validation

---

## 5. Unique Content by Branch

### phase4.7b-review-validation (23f8be4) - Unique Files
```
docs/planning/current_task.md                      | 4 +-
docs/planning/findings.md                          | 16 ++
docs/planning/phase4_7b_accuracy_validation_results.csv | 7 +
docs/planning/phase4_7b_accuracy_validation_summary.md | 49 ++++++
docs/planning/phase4_7b_branch_review.md           | 58 +++++++
docs/planning/phase4_7b_firmware_consistency_review.md | 79 +++++++++
docs/planning/phase4_7b_merge_readiness.md         | 90 ++++++++++
docs/planning/phase4_7b_nightly_artifact_review.md | 112 +++++++++++++
docs/planning/phase4_7b_pamap2_accuracy_audit.md   | 181 +++++++++++++++++++++
docs/planning/phase4_7b_pareto_update.md           | 24 +++
docs/planning/phase4_7b_test_health.md             | 26 +++
11 files changed, 644 insertions(+), 2 deletions(-)
```

### phase4.6-windows-memsafe-board (104a3f8) - Unique Files
```
docs/planning/phase4_6_runtime_profile_observations.csv | 7 ++
docs/planning/phase4_6_windows_memsafe_dscnn_results.md | 109 +++++++++++++++++++++
src/boards/esp32s3/swarmsense/include/swarmsense_model_profiler.h | 2 +-
3 files changed, 117 insertions(+), 1 deletion(-)
```

### phase4.5-windows-int8-board (3365401) - Unique Files
```
docs/planning/phase4_5_windows_int8_board_results.md | 143 +++++++++++++++++++++
src/autorole_model_store/autorole_model_store.c | 3 +
src/autorole_model_store/autorole_model_store.h | 4 +
src/boards/esp32s3/swarmsense/include/autorole_memory_policy.h | 1 +
src/boards/esp32s3/swarmsense/include/swarmsense_model_profiler.h | 2 +-
src/boards/esp32s3/swarmsense/swarmsense_model_profiler.cpp | 2 +-
6 files changed, 153 insertions(+), 2 deletions(-)
```

---

## 6. Recommendations

### ALREADY_MERGED_DELETE (Safe to delete - fully merged elsewhere)

**origin/phase4.5-windows-int8-board**
- Status: 1 commit (3365401) ahead of main
- Evidence: Commit 3365401 is contained in phase4.5-reconcile, phase4.6-windows-memsafe-board, nightly/phase4.7-autonomy, and phase4.7b-review-validation
- Unique content: Windows INT8 board results (docs + 2 source files)
- Verdict: ALREADY_MERGED_DELETE - all content propagated to later branches

### MERGE (Valuable content not in main, needs merge)

**origin/phase4.7b-review-validation**
- Status: 16 commits ahead of main, contains all Phase 4.7 content + Phase 4.7b review docs
- Evidence: 23f8be4 is unique review commit not in any other branch; rest is superset of all other unmerged branches
- Unique content: 11 files with Phase 4.7b review/audit documentation (644 lines)
- Verdict: MERGE - review docs are ready, branch represents the latest integrated Phase 4.7 work

### DELETE_STALE (Superseded by another unmerged branch)

**origin/nightly/phase4.7-autonomy**
- Status: 15 commits ahead of main; strictly contained in phase4.7b-review-validation
- Evidence: phase4.7b-review-validation has all nightly commits + 1 unique (23f8be4)
- Verdict: DELETE_STALE - superseded by phase4.7b-review-validation

**origin/phase4.6-windows-memsafe-board**
- Status: 10 commits ahead of main; strictly contained in nightly/phase4.7-autonomy
- Evidence: nightly has all phase4.6 commits + 5 more (Cycles 1-4)
- Verdict: DELETE_STALE - superseded by nightly/phase4.7-autonomy

**origin/phase4.5-reconcile**
- Status: 9 commits ahead of main; strictly contained in phase4.6-windows-memsafe-board
- Evidence: phase4.6 has all reconcile commits + 1 unique (104a3f8)
- Verdict: DELETE_STALE - superseded by phase4.6-windows-memsafe-board

**origin/phase4.4-v3d-server-memsafe**
- Status: 3 commits ahead of main; contained in phase4.5-reconcile
- Evidence: merge commit 749d115 in phase4.5-reconcile
- Verdict: DELETE_STALE - merged into phase4.5-reconcile, propagated to later branches

### Local-only Branches

| Local Branch | Recommendation |
|--------------|----------------|
| `main` | KEEP_ACTIVE |
| `nightly/phase4.7-autonomy` | DELETE_STALE - superseded by phase4.7b-review-validation |
| `phase4.4-v3d-server-memsafe` | DELETE_STALE - merged into phase4.5-reconcile |
| `phase4.5-reconcile` | DELETE_STALE - superseded by phase4.6 |
| `phase4.7b-review-validation` | KEEP_ACTIVE - pending merge to main |

---

## 7. Summary and Action Plan

### Immediate Actions

1. **Merge `phase4.7b-review-validation` to `main`**
   - This branch contains all valuable work from phases 4.4-4.7
   - Contains 16 commits of documentation and test results
   - Has unique Phase 4.7b review docs (23f8be4) not found anywhere else

2. **Delete stale remote branches after merge:**
   - `origin/nightly/phase4.7-autonomy`
   - `origin/phase4.6-windows-memsafe-board`
   - `origin/phase4.5-reconcile`
   - `origin/phase4.4-v3d-server-memsafe`
   - `origin/phase4.5-windows-int8-board` (already absorbed)

3. **Delete stale local branches:**
   - `nightly/phase4.7-autonomy`
   - `phase4.4-v3d-server-memsafe`
   - `phase4.5-reconcile`

### Branch Deletion Order (to preserve history)
```
# After merging phase4.7b-review-validation to main:
git push origin --delete phase4.7b-review-validation  # Keep if want to preserve tag

# Delete in reverse-dependency order (branches that were absorbed into others):
git push origin --delete nightly/phase4.7-autonomy
git push origin --delete phase4.6-windows-memsafe-board
git push origin --delete phase4.5-reconcile
git push origin --delete phase4.4-v3d-server-memsafe
git push origin --delete phase4.5-windows-int8-board

# Delete local stale branches:
git branch -d nightly/phase4.7-autonomy
git branch -d phase4.4-v3d-server-memsafe
git branch -d phase4.5-reconcile
```

---

## 8. Notes

- The current working directory is `/home/appuser/projects/swarm_research` which is a different repo (swarmsense-har-mainline branch)
- The `phase4.7b-review-validation` branch is currently checked out in the local AutoRole repo
- `origin/phase4.5-windows-int8-board` and `origin/phase4.6-windows-memsafe-board` exist only as remote branches (not checked out locally)
