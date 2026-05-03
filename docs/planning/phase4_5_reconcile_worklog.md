# Phase 4.5 Reconcile Worklog

## Workstreams

| # | Agent | Task | Status |
|---|-------|------|--------|
| A | git-merge | Branch audit + create reconcile branch | IN PROGRESS |
| B | board-results | Integrate Windows board metrics | PENDING |
| C | memsafe-agent | Integrate server memsafe DS-CNN docs | PENDING |
| D | analyzer-calibration | Document static vs actual arena discrepancy | PENDING |
| E | docs-test-agent | Update planning docs, run tests, commit | PENDING |

## Board Proven Results (from Windows branch 3365401)

| Model | invoke_us | Arena | Heap | Status |
|-------|-----------|-------|------|--------|
| CNN1D_SMALL_INT8 | 38,615 | 64KB | 266,944 | SUCCESS |
| CNN1D_TINY_INT8 | 38,619 | 64KB | - | SUCCESS |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128KB | - | SUCCESS (64KB insufficient) |
| CNN1D_SMALL_FP32 | 86,606 | - | - | historical baseline |

## Memory-Safe DS-CNN Candidates (from server branch e9896b4)

| Candidate | Est. Peak | model_data | Status |
|-----------|-----------|------------|--------|
| dscnn_memsafe_stride2_int8 | 144KB | YES | board_pending |
| dscnn_memsafe_micro_int8 | 72KB | YES | board_priority |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | YES | board_priority |
| dscnn_memsafe_early_pool_int8 | 144KB | NO | architectural proxy |

## Analyzer Calibration Finding

- **Server flag**: DS-CNN v2 tiny INT8 → 288KB peak → BLOCKED
- **Windows reality**: Runs at 128KB arena
- **Error**: Static analyzer overestimates by ~2.25x
- **Causes**: TFLM buffer reuse, scratch allocation not modeled
- **Fix**: Add actual_min_arena_bytes to schema, calibrate error ratio