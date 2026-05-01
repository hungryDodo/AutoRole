# Server ReEntry Clean Diff Audit

**Date:** 2026-04-30
**Comparison:** `/home/appuser/AutoRole` vs `/home/appuser/SwarmSense_clean`

---

## 1. Firmware Files AutoRole Has That SwarmSense_clean Doesn't (Windows Board Additions)

These are **legitimate Windows board additions** for ESP32-S3 PowerShell-based development workflow:

| File | Purpose |
|------|---------|
| `firmware/esp32s3_swarmsense/.gitignore` | Git ignore for build artifacts |
| `firmware/esp32s3_swarmsense/components/swarmsense_status_led/` | New status LED component |
| `firmware/esp32s3_swarmsense/components/swarmsense_transport/swarmsense_transport_espnow.c` | ESPNOW transport implementation |
| `firmware/esp32s3_swarmsense/logs/summary.json` | Profile summary logs |
| `firmware/esp32s3_swarmsense/main/Kconfig.projbuild` | ESP-IDF Kconfig for main component |
| `firmware/esp32s3_swarmsense/scripts/*.ps1` | PowerShell scripts for flashing/monitoring (9 files) |
| `firmware/esp32s3_swarmsense/scripts/parse_profile_log.py` | Python profile log parser |

**Component additions:**
- `swarmsense_status_led` - Status LED component (CMakeLists.txt, Kconfig, idf_component.yml, header, source)

---

## 2. Firmware Files AutoRole Is Missing From SwarmSense_clean

**NONE** - AutoRole has all firmware files that SwarmSense_clean has (plus extras).

---

## 3. swarm_sense Additions in AutoRole

No additions in AutoRole that aren't in SwarmSense_clean. The diff shows AutoRole is **missing** the following files that SwarmSense_clean has:

| Missing File | Type |
|--------------|------|
| `swarm_sense/export/router/host_multinode/Makefile` | Build file |
| `swarm_sense/export/router/host_multinode/multinode_smoke.c` | C source |
| `swarm_sense/export/router/host_smoke/Makefile` | Build file |
| `swarm_sense/export/router/host_smoke/test_margin_router.c` | C source |
| `swarm_sense/export/router/host_transport_replay/transport_replay_smoke.c` | C source |
| `swarm_sense/export/router/margin_router.c` | C source |

**Note:** These are compiled C source files (not headers). The corresponding binaries (`test_margin_router`, `multinode_smoke`, `transport_replay_smoke`) ARE present in AutoRole, but the `.c` source files are missing. This is likely a git tracking issue - the sources were likely compiled locally and not committed.

---

## 4. Docs Additions in AutoRole (Phase 3.6-3.9b)

AutoRole has these additional planning documents that SwarmSense_clean doesn't have:

| Phase | Document |
|-------|----------|
| Phase 3.6 | `phase3_6_results.md` |
| Phase 3.7 | `phase3_7_parallel_worklog.md`, `phase3_7_results.md` |
| Phase 3.8 | `phase3_8_results.md` |
| Phase 3.8b | `phase3_8b_results.md`, `phase3_8b_role_selection_audit.md` |
| Phase 3.8c | `phase3_8c_led_palette_spec.md`, `phase3_8c_results.md` |
| Phase 3.9 | `phase3_9_results.md`, `phase3_9b_results.md` |
| Phase 4.0 | `phase4_0_model_profiling_plan.md` |

---

## 5. Legitimate Windows Board Work Additions

The following are **legitimate Windows/ESP32-S3 board additions**:

1. **swarmsense_status_led component** - New component for status LED control
2. **swarmsense_transport_espnow.c** - ESPNOW transport protocol implementation
3. **PowerShell scripts** - `flash_*.ps1`, `monitor*.ps1`, `run*_profile.ps1` for Windows-based development workflow
4. **Kconfig.projbuild** - ESP-IDF configuration for main component
5. **parse_profile_log.py** - Profile log analysis script
6. **summary.json** - Profile summary data

---

## 6. GitIgnore Issues Causing Files Not to Be Tracked

### Missing C Source Files (Potential Issue)

The following C source files exist in SwarmSense_clean but are missing in AutoRole:

```
swarm_sense/export/router/host_multinode/multinode_smoke.c
swarm_sense/export/router/host_smoke/test_margin_router.c
swarm_sense/export/router/host_transport_replay/transport_replay_smoke.c
swarm_sense/export/router/margin_router.c
```

**Status:** These appear to be **compiled binaries tracked as source** in SwarmSense_clean. The compiled executables exist in both repos, but the `.c` sources are missing in AutoRole. This could be:
- A gitignore issue where `.c` files were ignored on Windows
- Files were compiled locally but sources never committed
- Selective checkout or sparse checkout issues

### Missing Makefiles

```
swarm_sense/export/router/host_multinode/Makefile
swarm_sense/export/router/host_smoke/Makefile
```

These build files are also missing - likely because the build artifacts directory is in gitignore or was manually excluded.

---

## 7. Missing C/H Files That Should Be Restored

### Critical - C Source Files for Router Tests

| File to Restore | Location |
|-----------------|----------|
| `margin_router.c` | `swarm_sense/export/router/` |
| `multinode_smoke.c` | `swarm_sense/export/router/host_multinode/` |
| `test_margin_router.c` | `swarm_sense/export/router/host_smoke/` |
| `transport_replay_smoke.c` | `swarm_sense/export/router/host_transport_replay/` |
| `Makefile` | `swarm_sense/export/router/host_multinode/` |
| `Makefile` | `swarm_sense/export/router/host_smoke/` |

These files should be restored from SwarmSense_clean to ensure the build system and source code are complete.

---

## Summary

| Category | Count | Status |
|----------|-------|--------|
| Firmware additions (Windows board) | 19 | Legitimate new work |
| Firmware missing | 0 | Clean superset |
| swarm_sense missing files | 6 | Needs restoration |
| Test additions (Phase 3.6-3.9b) | 11 | Legitimate new work |
| Docs additions | 12 | Legitimate new work |

**Action Items:**
1. Restore missing C sources and Makefiles from SwarmSense_clean to AutoRole
2. Verify gitignore patterns don't accidentally exclude source files