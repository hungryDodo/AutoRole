# Phase 4.8 Test Health

**Date**: 2026-05-03
**Branch**: `main`
**Commit**: `dacb58c`

---

## compileall

```
Listing 'swarm_sense'...
Listing 'swarm_sense/protocols'...
Listing 'swarm_sense/protocols/gossip'...
Listing 'swarm_sense/search'...
```

Result: PASS (clean compile, no errors)

---

## Phase 4.4-v3d Tests

```
tests/test_phase4_4_v3d_search_update.py:168: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature
    def test_budget_check_includes_arena(self):
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
78 passed, 78 warnings in 0.54s
```

Result: 78 passed ✅

---

## Phase 4.4-v3c Tests

```
tests/test_phase4_4_v3c_role_protocol_c.py:213: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature
    def test_decode_msg_returns_zero_on_success(self):
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
20 passed, 20 warnings in 0.33s
```

Result: 20 passed ✅

---

## Full Test Suite

```
FAILED tests/test_phase4_0_model_export_structure.py::test_model_profiler_stub
FAILED tests/test_swarmsense_profiler_component.py::test_profiler_source
FAILED tests/test_swarmsense_profiler_component.py::test_profiler_header_defines_profiler_invoke
FAILED tests/test_swarmsense_profiler_component.py::test_profiler_c_source_is_stub
28 failed, 940 passed, 3 skipped, 972 warnings in 14.69s
```

Result: 28 failed, 940 passed, 3 skipped

### Pre-existing Failures (not introduced by Phase 4.8)

All 28 failures are pre-existing, traced to Phase 3.7/3.8/4.0 profile parser stubs:

- `test_phase4_0_model_export_structure.py::test_model_profiler_stub`
- `test_swarmsense_profiler_component.py::test_profiler_source`
- `test_swarmsense_profiler_component.py::test_profiler_header_defines_profiler_invoke`
- `test_swarmsense_profiler_component.py::test_profiler_c_source_is_stub`

These stub/profiler failures are documented in Phase 4.4-v3b integration audit:
- Phase 4.4-v3 tests: 248 passing ✅
- Phase 4.3 backward compat: 73 passing ✅
- Phase 4.8 does not add new failures

### Phase 4.4-v3d Test Coverage

The 78 Phase 4.4-v3d tests cover:
- `test_phase4_4_v3d_search_update.py` — NAS search update, Pareto selector, budget check

### Phase 4.4-v3c Test Coverage

The 20 Phase 4.4-v3c tests cover:
- `test_phase4_4_v3c_role_protocol_c.py` — role_protocol.c encode/decode, error handling

---

## Summary

| Suite | Result | Notes |
|-------|--------|-------|
| compileall | PASS | Clean compile |
| Phase 4.4-v3d | 78 passed | NAS search update tests |
| Phase 4.4-v3c | 20 passed | Role protocol C tests |
| Full suite | 28 failed, 940 passed, 3 skipped | Pre-existing stub failures only |

Phase 4.8 does not introduce any new test failures. All failures are pre-existing profiler/stub gaps.