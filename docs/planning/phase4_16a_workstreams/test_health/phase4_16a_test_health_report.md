# Phase 4.16a Test Health Report

## Test Count Summary

| Category | Count |
|---|---|
| Total tests (excluding v3_peak_memory) | 1169 |
| Passed | 1063 |
| Failed | 104 |
| Skipped | 2 |
| Errors (collection) | 1 |

## Phase 4.15b Tests Result

**Status: PASSING**

```
12 passed, 12 warnings in 1.50s
```

## Phase 4.15 Tests Result

**Status: PASSING**

```
17 passed, 17 warnings in 1.41s
```

## Regression Count

- **Before fix**: Unknown (tests were failing previously)
- **After fix**: 104 failures remaining (from 1169 total tests)

## Remaining Failures by Category

### 1. Stale Test (1 file)
- `tests/test_phase4_9_cw_gossip.py` - ImportError: cannot import `NodeState` from `swarm_sense.gossip.cw_gossip`. The class was moved to `swarm_sense.roles.role_assignment_sim`. Test imports from old location.

### 2. Environment-Specific / Board-Only (multiple)
These tests check for firmware artifacts that only exist after ESP32S3 build or require actual hardware:

- `tests/test_phase4_4_v3d_espdl_route.py` (6 failures) - Files like `/home/appuser/AutoRole/swarm_sense/export/espdl/README.md` do not exist; build artifacts not present
- `tests/test_phase4_9_firmware_interfaces.py` (1 failure) - `test_flash_layout_reasonable` checks ESP32S3 partition layout
- `tests/test_router_c_smoke.py` (1 failure) - Permission denied on compiled C binaries
- `tests/test_router_host_multinode_smoke.py` (2 failures) - Permission denied on multinode binaries
- `tests/test_swarmsense_profiler_component.py` (4 failures) - C source/profiler stubs only exist after firmware build

### 3. Real Regressions (4 failures)
`tests/test_phase4_4_v3d_search_update.py`:
- `test_cnn1d_search_space_includes_int8` - KeyError: 'dtype' (schema format changed)
- `test_cnn1d_search_space_pooling_stride` - 'pooling_stride' not in search space dict
- `test_dscnn_early_pooling_candidate` - TypeError: unexpected 'pointwise_channels' arg
- `test_dscnn_search_space_has_early_pooling` - 'early_pooling' not in search space

### 4. Optional Dependency (implied)
Firmware/build-related tests may fail when ESP32 toolchain is not installed.

## Action Items

1. **Stale test fix** (simple): Update `tests/test_phase4_9_cw_gossip.py` import from `swarm_sense.gossip.cw_gossip` to `swarm_sense.roles.role_assignment_sim` for `NodeState`.

2. **Board-only tests** (environment): These should be marked `skip_if_not_board()` or moved to a firmware-specific test suite that only runs in the Docker container with toolchain. Cannot fix on Linux host.

3. **Real regressions** (complex): The `test_phase4_4_v3d_search_update.py` failures indicate API changes in the search space/config system. Requires investigation into whether the tests need updating to match new schema format or the code needs to expose the missing keys ('dtype', 'pooling_stride', 'early_pooling').

4. **C smoke tests** (permissions): Binaries compiled with execute permission issues - may need `chmod +x` in the build process or running with appropriate permissions.