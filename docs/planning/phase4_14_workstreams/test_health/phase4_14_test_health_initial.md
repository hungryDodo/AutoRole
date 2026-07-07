# Phase 4.14 Test Health Report - Initial

## compileall Result
**PASS** - Exit code 0. All Python files in swarm_sense compiled successfully.

## Phase 4.14 Test Results
No test files found matching `tests/test_phase4_14*.py`.

## Phase 4.13 Test Results
**24 passed, 24 warnings** - All Phase 4.13 tests passing.

## Legacy Test Results (4.12, 4.11, 4.10)
**1 failed, 50 passed, 51 warnings**

Failure:
- `tests/test_phase4_10_python_env.py::test_conda_can_import_torch` - AssertionError

## Pre-existing Failures

### Phase 4.4
- `tests/test_phase4_4_v3_peak_memory.py` - ModuleNotFoundError: No module named 'pandas'

### Router Tests (3 failures)
- `tests/test_router_c_smoke.py::test_c_smoke_make_test` - AssertionError
- `tests/test_router_host_multinode_smoke.py::test_host_multinode_smoke_runs` - Failed
- `tests/test_router_host_multinode_smoke.py::test_multinode_smoke_deterministic` - Failed

### Profiler Tests
No profiler tests found.

## Phase 4.14 New Test Count
**0** - No Phase 4.14 test files exist yet.

## Summary
- compileall: PASS
- Phase 4.14: No tests yet
- Phase 4.13: All passing
- Legacy: 1 pre-existing failure (torch import check)
- Pre-existing failures in Phase 4.4 and router tests remain unfixed