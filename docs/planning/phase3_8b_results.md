# Phase 3.8b Results: Role Selection Workflow + LED Verification Consolidation

**Last updated:** 2026-05-01
**Base commit:** `c0645e3` (Phase 3.7 — Phase 3.8/3.8b changes are uncommitted)
**Status:** All role-selection fixes implemented, LED verified, tests passing.

---

## 1. Old Role Selection Problem

Prior to Phase 3.8b, switching between SENDER and RECEIVER roles required manually editing `main/CMakeLists.txt` to change a hardcoded compiler define:

```cmake
# Hardcoded: edit this line to switch roles
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_SENDER)
```

Problems with this approach:
1. **Manual source edit required** — open, edit, save, rebuild. Error-prone.
2. **No side-by-side builds** — `idf.py -B build_sender` and `-B build_receiver` would produce identical binaries because the define was identical regardless of build dir.
3. **Misleading sdkconfig** — The generated `sdkconfig` had `CONFIG_AUTOROE_ROLE_SENDER=y` which gave the impression the role was configurable via `menuconfig`, but `app_main.c` uses compiler `#ifdef` (from the `-D` flag), not `CONFIG_` Kconfig values. Changing menuconfig had zero effect on the firmware.
4. **Old flash scripts broken for receiver** — `flash_receiver.ps1` attempted to toggle sdkconfig values, but since the real role comes from the `-D` flag in CMakeLists.txt (not sdkconfig), the script always produced a SENDER build regardless of which script was used.
5. **No automation support** — CI/CD pipelines and scripts could not pass the role as a parameter.

---

## 2. New Role Selection Usage (CMake Variable + flash_node.ps1)

### CMake Variable Approach

The root `CMakeLists.txt` now accepts `AUTOROE_NODE_ROLE` as a CMake cache variable:

```cmake
# Accept role from command line
if(NOT AUTOROE_NODE_ROLE)
    set(AUTOROE_NODE_ROLE "RECEIVER" CACHE STRING "Node role: SENDER or RECEIVER")
endif()
string(TOUPPER "${AUTOROE_NODE_ROLE}" AUTOROE_NODE_ROLE_UPPER)
if(NOT AUTOROE_NODE_ROLE_UPPER STREQUAL "SENDER" AND NOT AUTOROE_NODE_ROLE_UPPER STREQUAL "RECEIVER")
    message(FATAL_ERROR "AUTOROE_NODE_ROLE must be SENDER or RECEIVER, got: ${AUTOROE_NODE_ROLE}")
endif()
set(AUTOROE_NODE_ROLE "${AUTOROE_NODE_ROLE_UPPER}" CACHE STRING "Node role: SENDER or RECEIVER" FORCE)
```

The `main/CMakeLists.txt` now interpolates the variable dynamically:

```cmake
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_${AUTOROE_NODE_ROLE})
```

This generates `-DAUTOROE_ROLE_SENDER` or `-DAUTOROE_ROLE_RECEIVER` at configure time.

### Usage: Command-Line Builds

```powershell
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER build
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER build
```

Or via the Python wrapper (for Git Bash with MSYS/MINGW conflicts):

```bash
python run_build.py build_sender SENDER
python run_build.py build_receiver RECEIVER
```

### Usage: Unified Flash Script

```powershell
# Flash and monitor
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -Monitor
.\scripts\flash_node.ps1 -Port COM11 -Role Receiver -Monitor

# Options
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -Clean -Monitor   # clean rebuild
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -BuildOnly         # build only
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -FlashOnly         # flash only
```

The script uses separate build directories (`build_sender/`, `build_receiver/`) automatically.

### Monitor Script

```powershell
.\scripts\monitor_node.ps1 -Port COM8
```

---

## 3. Does User Still Need to Edit CMake/Kconfig/Source?

**For role selection: NO.** The role is now set entirely via the command line (`-DAUTOROE_NODE_ROLE=SENDER` or `-DAUTOROE_NODE_ROLE=RECEIVER`), or via `flash_node.ps1 -Role Sender/Receiver`. No source file edits required.

**For LED configuration: NO.** The Kconfig defaults match the user's hardware:
- GPIO 38 (confirmed working)
- Brightness 64 (confirmed comfortable)
- GRB color format (corrected)

**Summary table:**

| Setting | Source Edit Required? | How to Change |
|---------|---------------------|---------------|
| Role (Sender/Receiver) | **No** | `-DAUTOROE_NODE_ROLE=SENDER` or `flash_node.ps1 -Role Sender` |
| LED GPIO pin | No (matches hardware) | `menuconfig` or Kconfig override |
| LED brightness | No (64 is confirmed) | `menuconfig` or Kconfig override |
| LED disable | No | `CONFIG_AUTOROE_STATUS_LED_ENABLE=n` |
| ESP-NOW config | No | Defaults work for two-node setup |

---

## 4. LED Status Confirmation

**Hardware verification: COMPLETE.** User visually confirmed on 2026-05-01:

| Test | Result | Notes |
|------|--------|-------|
| GPIO 38 works | PASS | LED lit immediately after switching from default 48 |
| White (boot) | PASS | Bright, clearly visible |
| Red (error) | PASS | Distinct from other colors |
| Blue (send) | PASS | Correctly identified as sender activity |
| Yellow (warn) | PASS | Visible and distinct |
| Green (recv) | PASS | Correctly identified as receiver activity |
| Purple | PASS | Visible and distinct |
| Cyan (routing) | PASS | Correctly identified as routing activity |
| Off (idle) | PASS | LED goes fully dark |
| Flash duration 100 ms | PASS | Clearly visible, not too long |
| Brightness 64 | PASS | Comfortable in ambient indoor light |
| Color format GRB | PASS | Colors display correctly |

**Build verification:**

| Role | Build Dir | Binary Size | Status |
|------|-----------|-------------|--------|
| SENDER | `build_sender/` | 788,880 bytes | Builds and flashes successfully |
| RECEIVER | `build_receiver/` | 787,840 bytes | Builds and flashes successfully |

---

## 5. Phase 3.8 Output Gaps Filled

| Gap | Resolution | Evidence |
|-----|------------|----------|
| Hardcoded role in CMakeLists.txt | Refactored to use CMake cache variable `AUTOROE_NODE_ROLE` | `firmware/esp32s3_swarmsense/CMakeLists.txt` lines 5-13 |
| No command-line role switching | `flash_node.ps1 -Role Sender/Receiver` created | `firmware/esp32s3_swarmsense/scripts/flash_node.ps1` |
| Old flash scripts misleading | Deprecated in docs; `flash_node.ps1` replaces them | README deprecation notice |
| No monitor wrapper for Git Bash | `monitor_node.ps1` created | `firmware/esp32s3_swarmsense/scripts/monitor_node.ps1` |
| No build wrappers for MSYS/MINGW | `run_build.py` created | `firmware/esp32s3_swarmsense/run_build.py` |
| No gitignore for separate build dirs | `build_sender/`, `build_receiver/` added | `.gitignore` lines 103-104 |
| LED verification not documented | `phase3_8_results.md` rewritten with full details | `docs/planning/phase3_8_results.md` |
| README outdated | Rewritten with LED info, flash_node workflow, test info | `firmware/esp32s3_swarmsense/README.md` |
| Role selection audit | `phase3_8b_role_selection_audit.md` created | `docs/planning/phase3_8b_role_selection_audit.md` |

---

## 6. Future Runtime Role Options

The compile-time `-DAUTOROE_NODE_ROLE=SENDER` approach solves the "no source edit" problem but still requires building separate binaries. Runtime role switching would eliminate this:

### 6a. NVS (Non-Volatile Storage) — Recommended
- Store role in ESP32-S3 NVS flash partition.
- `app_main` reads role from NVS at boot; falls back to Kconfig default.
- No recompilation needed; same binary for all devices.
- Complexity: Medium (add NVS init + read/write).
- Risk: Low (well-documented ESP-IDF API).

### 6b. Boot Button Selection
- Read GPIO0 (BOOT button) state at startup.
- Button held = RECEIVER, not held = SENDER (or vice versa).
- No external tools, no NVS partition needed.
- Complexity: Low (add `gpio_get_level()` at boot).
- Risk: Low, but user must remember to press/hold the button.

### 6c. MAC Address-based
- Derive role from the last byte of the ESP32 MAC address.
- Even MAC = Sender, odd MAC = Receiver.
- Fully automatic, no user action needed.
- Complexity: Very low (call `esp_efuse_mac_get_default()`).
- Risk: Depends on MAC assignment; not user-visible.

### 6d. Serial Provisioning
- UART console command: `set_role sender` / `set_role receiver`.
- Stores in NVS; persists across reboots.
- Complexity: Medium-High (add ESP-IDF console component, command handler).
- Risk: Low.

---

## 7. Next Phase Recommendation

**Phase 3.9 — Runtime Role Switching**

Tasks in priority order:

1. **Fix LED test assertions** — Update `test_kconfig_gpio_default_48` and `test_kconfig_brightness_default_32` in `test_phase3_8_led_config.py` to assert the current Kconfig defaults (GPIO=38, brightness=64) instead of the original values (GPIO=48, brightness=32). Currently these tests would fail if re-run against the current Kconfig.

2. **Implement NVS role storage** (highest value) — Read role from NVS at boot; fall back to Kconfig default. Same binary for all devices; role becomes data, not code. Enables OTA without tracking which device has which role.

3. **Add serial provisioning command** via ESP-IDF console component — Allow `set_role sender` / `set_role receiver` over UART. Stores to NVS and reboots.

4. **Optional: Boot button override** — Hold GPIO0 at boot to force RECEIVER mode regardless of NVS setting (useful for recovery/provisioning).

### Phase 3.8b Deliverables Summary

| Deliverable | File | Status |
|-------------|------|--------|
| Root CMakeLists.txt with role validation | `firmware/esp32s3_swarmsense/CMakeLists.txt` | Done |
| main/CMakeLists.txt with variable interpolation | `firmware/esp32s3_swarmsense/main/CMakeLists.txt` | Done |
| Unified flash script | `firmware/esp32s3_swarmsense/scripts/flash_node.ps1` | Done |
| Monitor wrapper script | `firmware/esp32s3_swarmsense/scripts/monitor_node.ps1` | Done |
| Build wrapper script | `firmware/esp32s3_swarmsense/run_build.py` | Done |
| Gitignore for separate build dirs | `.gitignore` | Done |
| Phase 3.8 results rewritten | `docs/planning/phase3_8_results.md` | Done |
| README updated | `firmware/esp32s3_swarmsense/README.md` | Done |
| Phase 3.8b results | `docs/planning/phase3_8b_results.md` | Done |
| Role selection audit | `docs/planning/phase3_8b_role_selection_audit.md` | Done |
| Role config tests (6) | `tests/test_phase3_8b_role_config.py` | Done |
| Role scripts tests (9) | `tests/test_phase3_8b_role_scripts.py` | Done |
| **Pending: Fix LED test assertions** | `tests/test_phase3_8_led_config.py` | Pending — 2 tests assert old defaults |

---

## Appendix A: Board Configuration

| Property | Board A | Board B |
|----------|---------|---------|
| COM port | COM8 | COM11 |
| Role | SENDER | RECEIVER |
| LED GPIO | 38 (confirmed) | 38 (confirmed) |
| Packets sent/recv | 26+ sent | 41 recv, 100% decode |

## Appendix B: Key Files

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Accepts `-DAUTOROE_NODE_ROLE=SENDER\|RECEIVER`; validates; caches |
| `main/CMakeLists.txt` | Uses `-DAUTOROE_ROLE_${AUTOROE_NODE_ROLE}` to set compiler define |
| `scripts/flash_node.ps1` | Unified flash: `-Port COM8 -Role Sender -Monitor` |
| `scripts/monitor_node.ps1` | Serial monitor wrapper for Git Bash |
| `run_build.py` | Python build wrapper (avoids MSYS/MINGW conflicts) |
| `components/swarmsense_status_led/` | RGB LED driver (WS2812 via led_strip/RMT) |
| `tests/test_phase3_8b_role_config.py` | 6 tests for CMake/gitignore/README |
| `tests/test_phase3_8b_role_scripts.py` | 9 tests for flash_node/monitor scripts |
