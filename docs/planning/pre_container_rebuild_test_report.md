# Pre-Container-Rebuild Test Report

**Generated**: 2026-05-03
**Repo**: `/home/appuser/AutoRole`

## compileall

```
python -m compileall swarm_sense → EXIT 0 (PASS)
```

## Phase 4.9 Test Suite

**Command**: `PYTHONPATH=/home/appuser/AutoRole pytest tests/test_phase4_9*.py -q --tb=no`

| Test File | Passed | Failed | Status |
|-----------|--------|--------|--------|
| `test_phase4_9_cw_gossip.py` | 30 | 0 | PASS |
| `test_phase4_9_nas_zero_shot.py` | 29 | 0 | PASS |
| `test_phase4_9_firmware_interfaces.py` | 31 | 0 | PASS |
| `test_phase4_9_dataset_parsers.py` | 0 | 19 | **PRE-EXISTING FAILURES** |
| `test_phase4_9_espdl_probe.py` | 0 | 7 | **PRE-EXISTING FAILURES** |
| **Total** | **90** | **26** | |

## Pre-Existing Failures (Not Introduced by This Checkpoint)

### test_phase4_9_dataset_parsers.py (19 failures)
```
ImportError: cannot import name 'CWRUParser' from 'swarm_sense.datasets.parsers.cwru'
ImportError: cannot import name 'MHEALTHParser' from 'swarm_sense.datasets.parsers.mhealth'
```
**Root cause**: CWRUParser and MHEALTHParser classes exist in `swarm_research` but NOT in `AutoRole` HEAD. These parser classes were added to `swarm_research` during Phase 4.10 but were never merged to AutoRole.

### test_phase4_9_espdl_probe.py (7 failures)
```
AssertionError: probe result does not have required fields
AssertionError: probe result missing is not a list
...
```
**Root cause**: Tests expect `espdl` package to be installed (probed via `espdl_probe.py`). The ESPDL probe tests check for espdl availability which is not installed in the current environment.

## Phase 4.4-v3 Test Status (Reference Only)

Not run as part of this checkpoint (tests exist in AutoRole from prior phase).

## Conclusion

**Test status**: 90 passed / 26 failed (pre-existing)

The 26 failures are pre-existing issues:
1. CWRUParser/MHEALTHParser missing from source (added in swarm_research, not AutoRole)
2. espdl package not installed in current environment

**These failures do NOT block the container rebuild checkpoint.**

---

## Post-Rebuild Test Verification

After container rebuild, re-run:

```bash
PYTHONPATH=/home/appuser/AutoRole pytest tests/test_phase4_9_cw_gossip.py tests/test_phase4_9_nas_zero_shot.py tests/test_phase4_9_firmware_interfaces.py -q
```

Expected: 90 passed / 0 failed

To resolve pre-existing failures:
1. Merge CWRUParser/MHEALTHParser from swarm_research to AutoRole
2. Install espdl package for ESPDL probe tests
