# Phase 4.5 Reconcile: Merge Server Branch and Windows Board Results

**Date:** 2026-05-02
**Status:** IN PROGRESS

## Branch Audit

| Item | Value |
|------|-------|
| Current branch | phase4.4-v3d-server-memsafe |
| Main HEAD | f4d5d2f (fix: Phase 4.4-v3c INT8 model_data) |
| origin/phase4.4-v3d-server-memsafe | e9896b4 (accessible) ✅ |
| origin/phase4.5-windows-int8-board | 3365401 (accessible) ✅ |
| Working tree | clean ✅ |

## Branches to Reconcile

1. **Server branch** (`origin/phase4.4-v3d-server-memsafe`):
   - e9896b4 - Memory-safe DS-CNN candidates, ESP-DL route correction, search updates
   - 3 commits beyond f4d5d2f

2. **Windows branch** (`origin/phase4.5-windows-int8-board`):
   - 3365401 - Real ESP32-S3 INT8 board profiling results
   - 1 commit beyond f4d5d2f

## Key Reconciliation Findings

### Board Results (Windows — Authoritative)
- CNN1D_SMALL_INT8: invoke_us=38,615, arena=64KB, heap=266,944 — SUCCESS, 2.24x faster than FP32
- CNN1D_TINY_INT8: invoke_us=38,619, arena=64KB — SUCCESS, same latency as small
- DS-CNN_V2_TINY_INT8: invoke_us=340,380, arena=128KB — SUCCESS at 128KB (64KB insufficient)

### Server Analyzer vs Windows Reality
- Server analyzer: DS-CNN v2 tiny INT8 flagged as 288KB peak → BLOCKED
- Windows real board: Runs at 128KB arena, albeit slow (340ms vs 38ms CNN1D)
- This is a major calibration finding — static analyzer is conservative

## Next Steps

1. Create phase4.5-reconcile branch from main
2. Merge server branch (e9896b4)
3. Merge Windows branch (3365401)
4. Resolve conflicts
5. Update docs with unified results
6. Commit and push to main