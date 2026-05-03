# Branch Cleanup Final Report

**Date:** 2026-05-03
**Repo:** /home/appuser/AutoRole
**Remote:** git@github.com:hungryDodo/AutoRole.git

## Final State

| Item | Value |
|------|-------|
| main HEAD | `c175295` — "docs: add branch cleanup audit doc" |
| Previous main HEAD | `f4d5d2f` |
| Push status | SUCCESS |

## Branches After Cleanup

| Branch | Status |
|--------|--------|
| `origin/main` | KEEP — protected |
| `origin/HEAD -> origin/main` | KEEP — pointer to main |

**All other remote branches deleted.**

## Branch Deletion Table

| Branch | Deleted? | Reason |
|--------|----------|--------|
| `origin/nightly/phase4.7-autonomy` | YES | Contained in phase4.7b-review-validation |
| `origin/phase4.7b-review-validation` | YES | Merged into main via integration branch |
| `origin/phase4.6-windows-memsafe-board` | YES | Contained in nightly/phase4.7-autonomy |
| `origin/phase4.5-reconcile` | YES | Contained in phase4.6-windows-memsafe-board |
| `origin/phase4.4-v3d-server-memsafe` | YES | Contained in phase4.5-reconcile |
| `origin/phase4.5-windows-int8-board` | YES | Contained in phase4.5-reconcile |

## Branches Merged into main

| Source Branch | Commits Added | Content |
|---------------|---------------|---------|
| `origin/nightly/phase4.7-autonomy` | 14 | Phase 4.6/4.7 cycles 1-4, Pareto, candidate YAMLs, path hardcoding fix, nightly summary |
| `origin/phase4.7b-review-validation` | 1 | Phase 4.7b review docs (accuracy audit, merge readiness, test health, firmware consistency) |

**Total: 15 commits merged via integration branch**

## Integration Branch Workflow

1. Created `branch-cleanup/reconcile` from main (`f4d5d2f`)
2. Merged `origin/nightly/phase4.7-autonomy` (14 commits)
3. Merged `origin/phase4.7b-review-validation` (1 unique commit)
4. Resolved no conflicts (nightly fully contained phase4.6, phase4.6 contained phase4.5, etc.)
5. Ran tests: 940 passed, 28 pre-existing failures
6. Merged integration branch into main
7. Pushed main
8. Deleted all 6 stale remote branches
9. Deleted local integration and stale branches
10. Pushed audit doc commit

## Project State After Cleanup

### Latency Baselines (Board-Proven — Windows)

| Model | Latency | Arena | Notes |
|-------|---------|-------|-------|
| CNN1D_SMALL_INT8 | 38,615μs | 64KB | Current latency baseline |
| dscnn_memsafe_tiny_stride4_int8 | 85,904μs | 64KB | Best DS-CNN latency |
| dscnn_memsafe_micro_int8 | 98,919μs | 64KB | |
| dscnn_memsafe_stride2_int8 | 170,700μs | 128KB | |
| DS-CNN_V2_TINY_INT8 | 340,380μs | 128KB | Too slow for latency budget |

### Accuracy Caveat

- DS-CNN accuracy advantage: **proxy-based inference only** (+0.002pp, within noise)
- Phase 4.7b 3-seed bounded: CNN1D=0.9424 mean, DS-CNN=0.9446 mean
- 0.9167 result was for DSCNNBaseline (stride2 at first pool), NOT board-proven `dscnn_memsafe_stride4_int8` (stride4 at first DWConv)
- **Phase 4.8 must directly measure accuracy of the board-proven model**

### Next Phase

**Phase 4.8: Direct Accuracy Measurement**
- Measure CNN1D_SMALL_INT8 vs dscnn_memsafe_stride4_int8 accuracy
- Same dataset (PAMAP2), same split, multi-seed
- Resolve proxy caveat — this is the blocking question before Phase 4.9

### Branch Strategy Going Forward

- **main** — stable, production-ready
- **One active development branch** at a time — currently no active branch needed (Phase 4.8 can be done in a short-lived branch or directly on main with careful commit discipline)
- When Phase 4.8 starts, create `phase4.8-direct-accuracy` if more than 1-2 days of work is expected

## GitHub Branches Now

```
main (protected)
```

Only `main` remains. All phase branches (4.4 through 4.7b) have been consolidated into main and deleted.

## Test Health

| Metric | Value |
|--------|-------|
| Passed | 940 |
| Failed | 28 (pre-existing, Phase 3.7/3.8/4.0 profile parsers) |
| Skipped | 3 |
| New failures introduced | 0 |

## Commands Run

```bash
# Audit
git fetch origin --prune
git branch -r --merged origin/main
git branch -r --no-merged origin/main
git log --oneline origin/main..origin/nightly/phase4.7-autonomy
git log --oneline origin/main..origin/phase4.7b-review-validation

# Integration
git checkout main
git pull origin main
git checkout -B branch-cleanup/reconcile
git merge --no-ff origin/nightly/phase4.7-autonomy
git merge --no-ff origin/phase4.7b-review-validation
python -m compileall swarm_sense
pytest tests/ -q

# Merge to main
git checkout main
git merge --no-ff branch-cleanup/reconcile
git push origin main

# Cleanup
git push origin --delete nightly/phase4.7-autonomy
git push origin --delete phase4.6-windows-memsafe-board
git push origin --delete phase4.5-reconcile
git push origin --delete phase4.4-v3d-server-memsafe
git push origin --delete phase4.5-windows-int8-board
git push origin --delete phase4.7b-review-validation
git branch -D branch-cleanup/reconcile nightly/phase4.7-autonomy phase4.4-v3d-server-memsafe phase4.5-reconcile phase4.7b-review-validation

# Final push
git add docs/planning/branch_cleanup_audit.md
git commit -m "docs: add branch cleanup audit doc"
git push origin main
```