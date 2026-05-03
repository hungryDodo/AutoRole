# Branch Cleanup Test Report

**Date:** 2026-05-03
**Repo:** /home/appuser/AutoRole
**Branch:** branch-cleanup/reconcile (HEAD: 390cc03)

## compileall

```
swarm_sense/ — clean compilation, no errors
```

## Phase-Specific Tests

| Test Suite | Result |
|------------|--------|
| test_phase4_4_v3d*.py | 78 passed |
| test_phase4_4_v3c*.py | 20 passed |

## Full Test Suite

| Metric | Value |
|--------|-------|
| Passed | 940 |
| Failed | 28 |
| Skipped | 3 |
| Warnings | 972 |
| Total | 972 |

## Pre-Existing Failures (Not Introduced by Merge)

All 28 failures are pre-existing from Phase 3.7/3.8/4.0 profile parsers:

```
tests/test_phase3_8_profile_parser_sanity.py::test_router_decisions_distinction
tests/test_phase3_8_profile_parser_sanity.py::test_startup_grace_note_present
tests/test_phase4_0_firmware_profiler_structure.py::test_profiler_header_api
tests/test_phase4_0_firmware_profiler_structure.py::test_profiler_stub_compiles_as_c
tests/test_phase4_0_firmware_profiler_structure.py::test_profiler_cmake_simple
tests/test_phase4_0_model_export_structure.py::test_model_profiler_stub
tests/test_swarmsense_profiler_component.py::test_profiler_source
tests/test_swarmsense_profiler_component.py::test_profiler_header_defines_profiler_invoke
tests/test_swarmsense_profiler_component.py::test_profiler_c_source_is_stub
(19 more same pattern)
```

## Verdict

**PASS** — No new failures introduced by branch cleanup merge.

Test suite is in the same state as before the integration branch was created. All Phase 4.4-v3d and v3c tests pass cleanly.