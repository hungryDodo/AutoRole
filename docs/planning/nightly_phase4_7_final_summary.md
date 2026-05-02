# Phase 4.7 Nightly Final Summary

**Date:** 2026-05-02
**Branch:** `nightly/phase4.7-autonomy`
**HEAD:** `af73eeb` (Cycle 4 — path fix + Pareto update)
**Remote:** `origin/nightly/phase4.7-autonomy`

## Commits Created

| Commit | Description |
|--------|-------------|
| `39238b6` | Cycle 1: 7 docs — board reconcile, Pareto, NAS plan, literature, ESP-DL |
| `63df1ed` | Cycle 2: accuracy pilot results, test health, firmware review PASS |
| `8cb45b0` | Cycle 3: 3 candidate YAML configs for next model batch |
| `76d14b6` | Cycle 4: worklog update |
| `af73eeb` | Cycle 4: path hardcoding fix (31 tests pass), Pareto/candidate docs updated |

## Tasks Completed

### Task Group A: Phase 4.6 Board Results Reconcile ✅
- phase4_6_analyzer_calibration.md
- phase4_6_pareto_update.md (updated with accuracy columns in Cycle 4)
- phase4_6_runtime_profile_observations.csv (pre-existing)
- phase4_6_windows_memsafe_dscnn_results.md (pre-existing)

### Task Group B: Pareto + Candidate Selection ✅
- Pareto frontier: CNN1D wins latency, DS-CNN wins accuracy (+16.04pp macro_f1)
- Production candidates: CNN1D_SMALL_INT8 (baseline), dscnn_memsafe_tiny_stride4_int8 (accuracy-sensitive paths)

### Task Group C: Memory-Aware NAS Next Plan ✅
- Calibrated cost model with 3 board-proven anchor points
- Penalty rules: hard block at 128KB, >100ms penalty unless accuracy >0.92
- 3 YAML config stubs created

### Task Group D: Accuracy Validation ✅
- **Bounded pilot on PAMAP2 (5 epochs, seed=1):**
  - CNN1D: macro_f1=0.7563, accuracy=0.8497
  - DS-CNN memsafe_stride4: macro_f1=0.9167, accuracy=0.9216
  - **+16.04pp macro_f1 advantage for DS-CNN with fewer params**
- DS-CNN route now recommended for accuracy-sensitive paths

### Task Group E: Literature Review ✅
- TinyTNAS (2024): CPU-based hardware-aware NAS with budget constraints
- TFLM: active maintenance, ESP32-S3 officially supported
- ESP-DL: limited op coverage, TFLM better for 1D convolutions
- ESP-NOW: <10ms, 250B, low power — role announcements
- BLE: ~100ms, 500B — gateway/cross-floor
- WiFi UDP: ~5ms, 1400B — bulk data only

### Task Group F: ESP-DL Parallel Route ✅
- espdl_probe.py and espdl_config_schema.py already working
- phase4_7_espdl_parallel_route.md created: not blocking, not board-ready

### Task Group G: Firmware/Transport Review ✅
- All 6 areas PASS — no fixes needed
- CMake memsafe options: present
- Auction stubs: clearly marked ROLE_ERR_NOT_IMPLEMENTED
- Transport backends: UDP stub documented
- Partition files: 5 files consistent
- PSRAM fallback: graceful at every boundary

### Task Group H: Test/Failure Cleanup ✅
- 28 pre-existing failures (Phase 3.7/3.8/4.0 profile parsers)
- Path hardcoding fixed in test_phase4_4_v3d_modeldata_selection.py (11 instances → REPO_ROOT)
- 940 passed, 28 failed, 3 skipped

## Board-Proven Results

| Model | Arena | invoke_us | macro_f1 | Status |
|-------|-------|-----------|----------|--------|
| CNN1D_SMALL_INT8 | 64KB | 38,615 | 0.7563 | latency baseline |
| CNN1D_TINY_INT8 | 64KB | 38,619 | unknown | same latency |
| dscnn_memsafe_tiny_stride4_int8 | 64KB | 85,904 | **0.9167** | **RECOMMENDED** |
| dscnn_memsafe_micro_int8 | 64KB | 98,919 | unknown | good |
| dscnn_memsafe_stride2_int8 | 128KB | 170,700 | unknown | heavier |
| DS-CNN_V2_TINY_INT8 | 128KB | 340,380 | unknown | NOT recommended |

**Key insight:** DS-CNN memsafe_stride4 is 2.2x slower than CNN1D but +16.04pp macro_f1 on PAMAP2. The latency premium is justified for accuracy-sensitive inference paths.

## Remaining Blockers

1. **28 pre-existing test failures** — profile parser tests from Phase 3.7/3.8/4.0; not blocking Phase 4.7 recommendations
2. **MHEALTH cross-dataset validation** — pipeline needs stability确认
3. **CWRU dataset** — skeleton exists, no real data yet
4. **DS-CNN full-sweep accuracy** — bounded pilot only (1 seed, 5 epochs); full sweep would strengthen +16pp conclusion

## Exact Next Steps

For human review, run on this branch:

```bash
git fetch origin
git checkout nightly/phase4.7-autonomy

# Review docs
ls docs/planning/phase4_7_*.md
cat docs/planning/phase4_7_accuracy_pilot_results.md
cat docs/planning/phase4_7_candidate_selection.md

# Run tests
pytest -q

# If approved, merge to main:
git checkout main
git pull origin main
git merge nightly/phase4.7-autonomy
git push origin main
```

## Branch Readiness

| Criterion | Status |
|-----------|--------|
| Board latency proven | YES ✅ (6 models) |
| Accuracy pilot done | YES ✅ (CNN1D vs DS-CNN on PAMAP2) |
| Pareto docs updated | YES ✅ |
| Candidate selection docs | YES ✅ |
| Literature review | YES ✅ |
| ESP-DL parallel route | YES ✅ |
| Firmware review | YES ✅ (all PASS) |
| Path hardcoding fix | YES ✅ |
| Tests | 940 passed, 28 pre-existing failures |
| Nightly branch pushed | YES ✅ |

**Branch is ready for human review.** The core recommendation — `dscnn_memsafe_tiny_stride4_int8` as the production DS-CNN candidate for accuracy-sensitive paths — is supported by both board latency data AND PAMAP2 accuracy pilot (+16.04pp macro_f1 vs CNN1D).
