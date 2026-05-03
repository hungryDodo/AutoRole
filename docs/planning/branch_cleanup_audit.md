# Branch Cleanup Audit

**Date:** 2026-05-03
**Repo:** /home/appuser/AutoRole
**Remote:** git@github.com:hungryDodo/AutoRole.git

## Current Main HEAD

| Item | Value |
|------|-------|
| Hash | `f4d5d2f` |
| Message | "fix: add Phase 4.4-v3c INT8 model_data + role_protocol encode/decode" |
| Date | May 1 |

## All Remote Branches

| Branch | Ahead of main | HEAD commit | Recommendation |
|--------|---------------|-------------|----------------|
| origin/main | — | f4d5d2f | KEEP (protected) |
| origin/phase4.4-v3d-server-memsafe | 3 commits | e9896b4 | MERGED_INTO_NIGHTLY |
| origin/phase4.5-windows-int8-board | 1 commit | 3365401 | MERGED_INTO_RECONCILE |
| origin/phase4.5-reconcile | 7 commits | 22e4362 | MERGED_INTO_NIGHTLY |
| origin/phase4.6-windows-memsafe-board | 8 commits | 104a3f8 | MERGED_INTO_NIGHTLY |
| origin/nightly/phase4.7-autonomy | 14 commits | f4d43f3 | **MERGE** |
| origin/phase4.7b-review-validation | 15 commits | 23f8be4 | **MERGE** |

## Commit Chain Analysis

```
main (f4d5d2f)
  └─ phase4.4-v3d-server-memsafe (e9896b4) — 3 unique commits
       └─ phase4.5-reconcile (22e4362) — merges v3d + windows-int8-board
            └─ phase4.6-windows-memsafe-board (104a3f8) — +1 commit
                 └─ nightly/phase4.7-autonomy (f4d43f3) — +6 commits
                      └─ phase4.7b-review-validation (23f8be4) — +1 commit
```

## Phase Chain Containment

| Branch | Contained by later branch? |
|--------|---------------------------|
| phase4.4-v3d-server-memsafe | YES — contained in phase4.5-reconcile (merged via 749d115) |
| phase4.5-windows-int8-board | YES — contained in phase4.5-reconcile (merged via 092b451) |
| phase4.5-reconcile | YES — fully contained in nightly/phase4.7-autonomy |
| phase4.6-windows-memsafe-board | YES — fully contained in nightly/phase4.7-autonomy |
| nightly/phase4.7-autonomy | YES — fully contained in phase4.7b-review-validation |
| phase4.7b-review-validation | TOP — no later branch |

## Detailed Commit Analysis

### phase4.4-v3d-server-memsafe (3 commits ahead of main)
```
2491b40 feat: add memory-safe DS-CNN candidates and ESP-DL parallel feasibility route (Phase 4.4-v3d)
5b22f1f fix: correct ESP-DL route from NO branch to parallel feasibility
e9896b4 docs: mark Phase 4.4-v3d complete in current_task.md
```
Status: **MERGED** into phase4.5-reconcile (commit 749d115). Not independently needed.

### phase4.5-windows-int8-board (1 commit ahead of main)
```
3365401 test: INT8 board profiling + role protocol smoke (Phase 4.5)
```
Status: **MERGED** into phase4.5-reconcile (commit 092b451). Not independently needed.

### phase4.5-reconcile (7 commits ahead of main)
Contains Phase 4.5 reconcile docs, analyzer calibration notes, memsafe candidates, Phase 4.6 runbook.
Status: **MERGED** into nightly/phase4.7-autonomy. Not independently needed.

### phase4.6-windows-memsafe-board (8 commits ahead of main)
Contains Phase 4.6 board profiling results for memsafe DS-CNN candidates.
Status: **MERGED** into nightly/phase4.7-autonomy. Not independently needed.

### nightly/phase4.7-autonomy (14 commits ahead of main)
Contains:
- Phase 4.6 board results reconciliation
- Phase 4.7 nightly cycles 1-4
- Pareto table updates
- Candidate YAML configs
- Path hardcoding fix
- Phase 4.7 final summary
Status: **MERGE** — contains unique Phase 4.7 content not in main.

### phase4.7b-review-validation (15 commits ahead of main)
Contains:
- Phase 4.7b review docs (accuracy audit, merge readiness, test health, firmware consistency)
- 3-seed accuracy validation results
- PAMAP2 pipeline audit with architecture mismatch caveat
Status: **MERGE** — top of chain, contains all prior phases.

## Merge Recommendation

**Only 2 branches need to be merged:**

1. **origin/nightly/phase4.7-autonomy** — 14 commits of Phase 4.6/4.7 content
2. **origin/phase4.7b-review-validation** — 1 additional commit (23f8be4 Phase 4.7b review docs)

The other 4 branches are fully contained as ancestors within these two.

## Delete Recommendation

After merge to main, delete these remote branches:
- `origin/phase4.4-v3d-server-memsafe` (merged into phase4.5-reconcile)
- `origin/phase4.5-windows-int8-board` (merged into phase4.5-reconcile)
- `origin/phase4.5-reconcile` (merged into nightly)
- `origin/phase4.6-windows-memsafe-board` (merged into nightly)
- `origin/nightly/phase4.7-autonomy` (merged into phase4.7b-review-validation)
- `origin/phase4.7b-review-validation` (merged into main)

## Active Development Branch

After cleanup, retain:
- `main` (protected)
- One active development branch for Phase 4.8: e.g., `phase4.8-direct-accuracy`

## Commands Run

```bash
git fetch origin --prune
git branch -r --merged origin/main
git branch -r --no-merged origin/main
git log --oneline origin/main..origin/nightly/phase4.7-autonomy
git log --oneline origin/main..origin/phase4.7b-review-validation
```