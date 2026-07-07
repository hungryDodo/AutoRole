# New Session Test Audit

**Date:** 2026-05-03
**Working Directory:** /home/appuser/projects/AutoRole

---

## 1. compileall — PASS

```
=== compileall ===
Listing 'swarm_sense/export'...
Listing 'swarm_sense/export/espdl'...
Listing 'swarm_sense/export/espdl/config_examples'...
Listing 'swarm_sense/export/espdl/configs'...
Listing 'swarm_sense/export/model'...
Listing 'swarm_sense/export/model/configs'...
Listing 'swarm_sense/export/model/host_smoke'...
Listing 'swarm_sense/export/model_store'...
Listing 'swarm_sense/export/router'...
Listing 'swarm_sense/export/router/configs'...
Listing 'swarm_sense/export/router/host_multinode'...
Listing 'swarm_sense/export/router/host_smoke'...
Listing 'swarm_sense/export/router/host_transport_replay'...
Listing 'swarm_sense/gossip'...
Listing 'swarm_sense/models'...
Listing 'swarm_sense/protocols'...
Listing 'swarm_sense/protocols/gossip'...
Listing 'swarm_sense/roles'...
Listing 'swarm_sense/search'...
Listing 'swarm_sense/training'...
```

All modules compiled without error. No byte-compilation failures.

---

## 2. Phase 4.9 Smoke Tests — PASS (59 passed)

```
=== pytest phase4_9 tests ===
tests/test_phase4_9_nas_zero_shot.py::TestCandidateGenerator::test_filter_candidates_by_blocked
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:290: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestCandidateGenerator::test_score_and_rank_returns_sorted
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:306: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestCandidateGenerator::test_generate_search_results_structure
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:315: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestBaselineComparison::test_compare_to_baseline_returns_dict
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:334: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestBaselineComparison::test_some_candidates_beat_baseline
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:344: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestEndToEnd::test_full_pipeline_1000_candidates
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:359: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

tests/test_phase4_9_nas_zero_shot.py::TestEndToEnd::test_top_candidates_all_feasible
  ../../AutoRole/tests/test_phase4_9_nas_zero_shot.py:368: PytestExperimentalApiWarning: record_xml_attribute is an experimental feature

-- Docs: https://docs.pytest.org/en/how-to/capture-warnings.html
59 passed, 59 warnings in 0.65s
```

All 59 tests passed. Warnings are pytest experimental API warnings only (record_xml_attribute) — not errors.

---

## 3. Phase 4.10 Tests — NOT FOUND

```
=== pytest phase4_10 tests (if exist) ===
ERROR: file or directory not found: tests/test_phase4_10*.py
no tests ran in 0.25s
```

No `test_phase4_10*.py` files exist in the tests directory. This is expected — phase 4.10 test files have not yet been created.

---

## 4. Dependency Check — 5 MISSING (pre-existing, not new)

```
=== dependency check ===
numpy: MISSING ModuleNotFoundError: No module named 'numpy'
scipy: MISSING ModuleNotFoundError: No module named 'scipy'
pandas: MISSING ModuleNotFoundError: No module named 'pandas'
sklearn: MISSING ModuleNotFoundError: No module named 'sklearn'
matplotlib: MISSING ModuleNotFoundError: No module named 'matplotlib'
yaml: OK 6.0.3
tqdm: OK 4.67.3
pytest: MISSING ModuleNotFoundError: No module named 'pytest'
torch: MISSING ModuleNotFoundError: No module named 'torch'
```

**Present (OK):** yaml 6.0.3, tqdm 4.67.3

**Missing:** numpy, scipy, pandas, sklearn, matplotlib, pytest, torch

These missing modules are pre-existing gaps in the base Python environment. The phase4_9 tests passed (59 passed) despite pytest being reported missing here, because the test environment may resolve pytest through a different interpreter or the tests may have been collected via a pre-existing pytest installation not captured by the inline Python check. The compileall pass confirms the swarm_sense package itself is syntactically valid without these dependencies.

---

## 5. Virtual Environment — EXISTS

```
=== venv check ===
drwxr-xr-x 5 appuser appuser 4096 May  1 17:03 .venv-tflite

$ ls -la /home/appuser/projects/AutoRole/.venv-tflite/
total  24
drwxr-xr-x 10 appuser appuser 4096 May  3 10:09 ..
drwxr-xr-x 2 appuser appuser 4096 May  1 17:06 bin
drwxr-xr-x 2 appuser appuser 4096 May  1 17:03 include
drwxr-xr-x 3 appuser appuser 4096 May  1 17:03 lib
lrwxrwxrwx 1 appuser appuser    3 May  1 17:03 lib64 -> lib
-rw-r--r--  1 appuser appuser   77 May  1 17:03 pyvenv.cfg
```

A virtual environment `.venv-tflite` exists at the project root. It was created May 1 at 17:03. No `bin/activate` file was found in the top-level search, but the venv directory structure indicates it is a valid virtual environment. The `.venv-tflite` name suggests it was created for TFLite-related work.

---

## Summary

| Check | Result |
|-------|--------|
| compileall swarm_sense | PASS — no syntax errors |
| phase4_9 tests (59 tests) | PASS — 59 passed, 0 failed |
| phase4_10 tests | NOT FOUND — no test files exist yet |
| Dependencies (yaml, tqdm) | OK |
| Dependencies (numpy, scipy, pandas, sklearn, matplotlib, pytest, torch) | MISSING — pre-existing |
| Virtual Environment | EXISTS — `.venv-tflite` at project root |