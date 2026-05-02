# Phase 4.4-v3b Artifact Safety Audit

Date: 2026-05-02
Task: Fix artifact safety issues in AutoRole git repository

---

## 1. BUILD ARTIFACTS CHECK

| Category | Status | Notes |
|----------|--------|-------|
| build/ directories | PASS | No `build/` directories tracked in git |
| sdkconfig files | PASS (warning) | Only `firmware/esp32s3_swarmsense/sdkconfig.defaults` tracked — this is a template defaults file, not a build output |
| managed_components/ | PASS | No `managed_components/` directories tracked |
| .bin/.elf/.map files | PASS | No binary artifacts tracked (firmware paths have `firmware/**/*.bin` etc. in .gitignore) |

---

## 2. COMPILED BINARIES FIXED

Three compiled host-side smoke test binaries were found as untracked files in the working tree. They were NOT committed to git — they were in the working directory but never staged.

**Binaries addressed:**
- `swarm_sense/export/router/host_multinode/multinode_smoke` (16280 bytes)
- `swarm_sense/export/router/host_smoke/test_margin_router` (16680 bytes)
- `swarm_sense/export/router/host_transport_replay/transport_replay_smoke` (16520 bytes)

**Action taken:**
- Added to `.gitignore` (lines 143-146):
  ```
  # Host smoke test binaries (compiled, not source)
  swarm_sense/export/router/host_multinode/multinode_smoke
  swarm_sense/export/router/host_smoke/test_margin_router
  swarm_sense/export/router/host_transport_replay/transport_replay_smoke
  ```

**Classification:** These are host-side smoke test binaries for router testing, NOT firmware build artifacts. They are compiled from `.c` source files in the same directories. Adding them to .gitignore ensures they will never be accidentally staged.

---

## 3. DATASETS/RAW CHECKS

| Directory | Status | Notes |
|-----------|--------|-------|
| datasets/ | PASS | In .gitignore (line 86) — external read-only data assets |
| llms/ | PASS | In .gitignore (line 87) |
| outputs/ | PASS | In .gitignore (line 78) |
| runs/ | PASS | In .gitignore (line 80) |

---

## 4. model_data_int8/

**Status:** Directory exists at `firmware/esp32s3_swarmsense/components/swarmsense_model/model_data_int8/`

**Contents:** Only `README.md` is present — no actual model data (.tflite, .bin, etc.) is tracked.

**Explanation:** The real model data is generated on Windows using TensorFlow and is not committed to the repository. The `model_data_int8/` directory contains only documentation (README.md), which is appropriate.

---

## 5. .gitignore COVERAGE

| Pattern | Status | Location |
|---------|--------|----------|
| `build/` | COVERED | Line 111 |
| `build_*/` | COVERED | Line 111 (generic glob covers `build_sender/`, `build_receiver/`, etc.) |
| `managed_components/` | COVERED | Line 116 |
| `sdkconfig` | COVERED | Line 114 |
| `*.bin` | COVERED | Line 124 |
| `*.elf` | COVERED | Line 125 |
| `*.map` | COVERED | Line 126 |
| `datasets/` | COVERED | Line 86 |
| `llms/` | COVERED | Line 87 |
| `outputs/` | COVERED | Line 78 |
| Host smoke binaries | COVERED | Lines 144-146 (just added) |

---

## 6. GIT STATUS SUMMARY

**Modified files in this session:**
- `.gitignore` — added 3 host smoke binary entries

**Untracked files (not committed, not tracked):**
- Host smoke binaries in `swarm_sense/export/router/host_*/` directories (now ignored)
- Various Phase 4.4 planning docs and analysis files
- Firmware component directories (autorole_model_store, swarmsense_protocol, etc.)

**Note on sdkconfig.defaults:** The file `firmware/esp32s3_swarmsense/sdkconfig.defaults` is tracked. This is an ESP-IDF configuration template file (defaults), not a build output. It is appropriate to track this file as it provides the baseline configuration for building the firmware. This is distinct from `sdkconfig` (actual build config with local paths) which is properly ignored.

---

## CONCLUSION

Artifact safety issues have been resolved:
1. 3 host-side smoke test binaries are now covered by .gitignore
2. No build artifacts are tracked in git
3. No datasets or raw data are tracked
4. .gitignore provides comprehensive coverage for all common build artifact patterns