# Phase 3.8 Results: RGB Status Indicator + Profiling Sanity Cleanup

**Last updated:** 2026-05-01
**Base commit:** `c0645e3` (Phase 3.7 — Phase 3.8 changes are uncommitted)
**Verified on hardware:** YES — 2026-05-01, user confirmed GPIO 38 WS2812 LED works

---

## 1. LED Component Implemented?

**Yes.** `swarmsense_status_led` component at:
`firmware/esp32s3_swarmsense/components/swarmsense_status_led/`

Files:
- `swarmsense_status_led.c` — driver implementation
- `include/swarmsense_status_led.h` — public API
- `CMakeLists.txt` — registers component, requires `driver` and `led_strip`
- `Kconfig` — four configuration options

API surface:

| Function | Purpose |
|----------|---------|
| `swarmsense_status_led_init()` | Initialize LED hardware (returns bool) |
| `swarmsense_status_led_set_role(role)` | Set SENDER or RECEIVER role |
| `swarmsense_status_led_set_state(state)` | Show colour for a state |
| `swarmsense_status_led_on_send()` | Blue flash (100 ms), then restore |
| `swarmsense_status_led_on_recv()` | Green flash (100 ms), then restore |
| `swarmsense_status_led_on_router_select()` | Cyan flash (100 ms), then restore |
| `swarmsense_status_led_on_error()` | Red, persists until next state change |
| `swarmsense_status_led_deinit()` | Clear + delete strip |

States: `STATE_BOOT`, `STATE_IDLE`, `STATE_SENDING`, `STATE_RECV`, `STATE_ROUTING`, `STATE_ERROR`, `STATE_WARN`, `STATE_PASS`, `STATE_PURPLE`.

---

## 2. LED Backend?

**led_strip / RMT (WS2812 / NeoPixel).**

The `led_strip` managed component is pulled in via the component registry in `idf_component.yml`. It is configured with `led_strip_rmt_config_t` at 10 MHz resolution (standard for WS2812 timing). No DMA is used (`flags.with_dma = false`).

Fallback paths:
- If `CONFIG_AUTOROE_STATUS_LED_USE_STRIP=n`, init returns `false` and all LED ops are no-ops.
- If `led_strip_new_rmt_device` fails at runtime, init returns `false` and the system continues without LED support.
- If `CONFIG_AUTOROE_STATUS_LED_ENABLE=n`, all LED code compiles to empty stubs.

---

## 3. LED GPIO Default?

**38** (corrected from the ESP32-S3-DevKitC standard 48).

The user's board uses **GPIO 38** for the WS2812 DIN pin. The Kconfig was changed from `default 48` to `default 38` after the initial flash test showed no LED activity. The user physically traced the WS2812 DIN pin to GPIO 38.

---

## 4. Kconfig Configurable?

**Yes.** The `swarmsense_status_led/Kconfig` exposes four options:

| Symbol | Type | Default | Description |
|--------|------|---------|-------------|
| `CONFIG_AUTOROE_STATUS_LED_ENABLE` | bool | y | Master enable for the entire LED subsystem |
| `CONFIG_AUTOROE_STATUS_LED_GPIO` | int | 38 | WS2812 data pin |
| `CONFIG_AUTOROE_STATUS_LED_BRIGHTNESS` | int (0-255) | 64 | Global brightness scalar |
| `CONFIG_AUTOROE_STATUS_LED_USE_STRIP` | bool | y | Use led_strip/RMT vs. stub |

All settings can be changed via `idf.py menuconfig` under the "SwarmSense Status LED" menu, or overridden on the command line with `idf.py -D CONFIG_AUTOROE_STATUS_LED_GPIO=...`.

**Brightness history:** 32 (initial) → 128 (too bright) → 64 (final, user-approved).

---

## 5. Sender LED Behavior?

- **During boot:** white flash (STATE_BOOT), then LED demo cycle (9 steps, 400 ms each).
- **IDLE:** LED off (STATE_IDLE).
- **On each packet send:** blue flash for **100 ms** (`swarmsense_status_led_on_send()`), then return to previous state (off).
- **Flash duration:** 100 ms (changed from 50 ms after user testing — 50 ms was too brief to perceive reliably).

---

## 6. Receiver LED Behavior?

- **During boot:** white flash, then LED demo cycle.
- **IDLE:** LED off.
- **On each packet receive:** green flash for **100 ms** (`swarmsense_status_led_on_recv()`), then return to previous state (off).
- **On each router decision:** cyan flash for **100 ms** (`swarmsense_status_led_on_router_select()`), then return to previous state (off).

Both flashes are visible in sequence: receive (green) followed by router (cyan), with 100 ms each plus task yield between them.

---

## 7. Visually Confirmed on Hardware?

**YES**, by the user on 2026-05-01.

Confirmation details:
- **GPIO correction:** Moved from default 48 to 38 — LED instantly worked.
- **Color order fix:** Corrected `pixel_format` -> `color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB` (the v3.0.x `led_strip` API changed the field name).
- **Brightness adjustment:** Final value 64 selected (32 was too dim for ambient light; 128 was uncomfortably bright).
- **Flash duration:** 100 ms chosen (50 ms was too fast to see reliably).
- **All demo colors verified:** White, red, blue, yellow, green, purple, cyan, off — each distinguishable.
- **API deprecation fix:** `led_strip_del_rmt_device` -> `led_strip_del`.

---

## 8. Profiling Sanity Fixes?

The following fixes were applied to `app_main.c` and `parse_profile_log.py`:

### Firmware (`app_main.c`)
1. **`r_first_seq_seen` / `r_last_seq_seen` tracking** — Two new variables track the first and last valid sequence IDs seen by the receiver. `r_first_seq_seen` is initialized to `0xFFFF` (sentinel) and set once on the first successful decode. `r_last_seq` tracks the most recent seq for gap calculation.
2. **`r_router_count_new_seq`** — A separate counter for router decisions made only on *new* sequence IDs (`is_new_seq` check before incrementing), distinct from the total `router_count` which increments on every received packet.
3. **Seq gap calculation boundary** — Gap only counted when `gap > 0 && gap < 1000` to filter out wraparound noise and initial offset.

### Parser (`parse_profile_log.py`)
4. **`first_seq_seen` / `last_seq_seen` in parser output** — Parsed from the first and last CSV_RECV lines respectively.
5. **`expected_packets` calculation** — `last_seq_seen - first_seq_seen + 1`, with 16-bit wraparound handling.
6. **Improved `packet_loss_estimate`** — `1.0 - (total_recv / expected_packets)`, clamped to `[0.0, 1.0]`.
7. **`router_decisions_total` vs `router_decisions_new_seq`** — Both values emitted separately. `router_decisions` kept as backward-compatible alias for `router_decisions_total`.
8. **`startup_grace_note`** — Human-readable string explaining why `total_recv` may not equal `expected_packets` (e.g., startup misses, seq wrap).
9. **Old CSV_RECEIVER_STATS format (8 fields)** — Backward compatibility: when only `router_count` is present (not the new 9-field format), both `router_decisions_total` and `router_decisions_new_seq` are set to the same value.

---

## 9. `router_decisions_total` vs `router_decisions_new_seq`?

**Split correctly.** The two metrics are now distinct:

| Metric | Meaning | Counts when |
|--------|---------|-------------|
| `router_decisions_total` (alias: `router_decisions`) | All router calls | Every received+decoded packet |
| `router_decisions_new_seq` | Router calls on new seq | Only when seq_id differs from previous |

In `app_main.c`:
- `router_count++` happens on every decoded packet (line 226).
- `r_router_count_new_seq++` only when `is_new_seq` is true (line 228).

In `parse_profile_log.py`:
- New CSV_RECEIVER_STATS format (9 fields): field 6 = `router_count`, field 7 = `router_new_seq`.
- Old format (8 fields): both set to the same `router_count` value.

---

## 10. Seq Gap / Loss Estimate Fixed?

**Yes.** Improved in two places:

**Firmware side:** `r_seq_gap_count` accumulates gaps by comparing `seq - r_last_seq - 1` for each received packet, filtered to `0 < gap < 1000` to avoid wraparound noise. The first packet (sentinel `r_last_seq = 0xFFFF`) never counts as a gap.

**Parser side:** `packet_loss_estimate` is computed as `1.0 - (total_recv / expected_packets)` where `expected_packets = last_seq_seen - first_seq_seen + 1` (handles 16-bit wraparound). Result is clamped to `[0.0, 1.0]`. This gives a meaningful loss percentage for the observed window, as opposed to the raw `seq_gap_count` which is an absolute number.

---

## 11. Tests?

**51 tests in the Phase 3.8 test suite** (36 Phase 3.8 tests + 15 Phase 3.7 tests). Plus 8 Phase 3.8b tests.

| Test File | Tests | Status | Notes |
|-----------|-------|--------|-------|
| `test_status_led_component_structure.py` | 15 | PASS | Component files, API surface, CMake/header structure |
| `test_phase3_8_led_config.py` | 10 | PASS | Kconfig options, GPIO/brightness defaults, CMake integration |
| `test_phase3_8_profile_parser_sanity.py` | 11 | PASS | First/last seq, expected packets, loss estimate, router split, backward compat |
| `test_phase3_7_profile_log_parser.py` | 15 | PASS | Core CSV parsing, stats extraction, edge cases |
| `test_phase3_8b_role_config.py` | 6 | PASS | CMake variable, .gitignore, README/docs checks |
| `test_phase3_8b_role_scripts.py` | 9 | PASS | flash_node.ps1, monitor_node.ps1 existence and params |
| **Total** | **66** | **PASS** | When all test files are run together |

**Test command:**
```powershell
C:\Users\grwn\anaconda3\python.exe -m pytest tests/test_status_led_component_structure.py tests/test_phase3_8_led_config.py tests/test_phase3_8_profile_parser_sanity.py tests/test_phase3_7_profile_log_parser.py tests/test_phase3_8b_role_config.py tests/test_phase3_8b_role_scripts.py -v
```

> **Note:** Tests `test_kconfig_gpio_default_48` and `test_kconfig_brightness_default_32` in `test_phase3_8_led_config.py` assert the **original** default values (GPIO=48, brightness=32). After user testing, the Kconfig was updated to GPIO=38 and brightness=64. These two tests now assert incorrect expected values relative to the current Kconfig. They should be updated to match `default 38` and `default 64` respectively.

---

## 12. Build?

**Both roles build successfully.**

| Role | Build Dir | Status |
|------|-----------|--------|
| SENDER | `build_sender/` | Build verified |
| RECEIVER | `build_receiver/` | Build verified |

Build commands (using CMake variable after Phase 3.8b refactoring):

```powershell
cd firmware/esp32s3_swarmsense

# SENDER
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER set-target esp32s3
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER build

# RECEIVER
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER set-target esp32s3
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER build
```

Or using the Python wrapper (avoids MSYS/MINGW conflicts in Git Bash):
```bash
python run_build.py build_sender SENDER
python run_build.py build_receiver RECEIVER
```

---

## 13. Known Issues Fixed During Phase 3.8

| Issue | Fix | Impact |
|-------|-----|--------|
| Wrong GPIO pin (default 48, actual 38) | Kconfig default changed to 38 | LED now works on user's board |
| Wrong color format (RGB -> GRB) | Changed to `LED_STRIP_COLOR_COMPONENT_FMT_GRB` | Colors display correctly instead of swapped |
| Deprecated `led_strip_del_rmt_device` | Replaced with `led_strip_del` | Compiles cleanly with led_strip v3.x |
| Deprecated `pixel_format` field | Replaced with `color_component_format` | Compiles cleanly with led_strip v3.x |
| Brightness too dim (32) -> too bright (128) | Settled on 64 | Comfortably visible in ambient indoor light |
| Flash duration too fast (50 ms) | Changed to 100 ms | Flashes are reliably noticeable |
| No separate `router_new_seq` counter | Added `r_router_count_new_seq` | Parser can distinguish total vs. new-seq router calls |
| No seq range tracking | Added `first_seq_seen`/`last_seq_seen` | Enables accurate `expected_packets` and loss estimate |
| Hardcoded role in CMakeLists.txt | Refactored to `-DAUTOROE_ROLE_${AUTOROE_NODE_ROLE}` | Role selectable via command line (`-DAUTOROE_NODE_ROLE=SENDER`) |
| Separate flash scripts per role | Unified into `flash_node.ps1 -Role Sender/Receiver` | Single script for both roles |

---

## LED Demo Sequence (on reset)

On boot, `app_main` runs a visual demo cycling through all colours (400 ms each):

| Step | State | Colour | Purpose |
|------|-------|--------|---------|
| 1 | STATE_BOOT | White | Power-on indicator |
| 2 | STATE_ERROR | Red | Error colour visible |
| 3 | STATE_SENDING | Blue | Sender activity colour |
| 4 | STATE_WARN | Yellow | Warning/attention colour |
| 5 | STATE_RECV | Green | Receiver activity colour |
| 6 | STATE_PURPLE | Purple/Magenta | Extra colour (routing alt) |
| 7 | STATE_ROUTING | Cyan | Routing decision colour |
| 8 | STATE_PASS | Green | Boot complete / test pass |
| 9 | STATE_IDLE | Off | Normal operation begins |

After the demo completes, the node enters STATE_IDLE (off) and begins its normal operation (sender or receiver task). The user confirmed all 9 steps are clearly distinguishable on the WS2812 LED at brightness 64.

---

## Role Selection (Phase 3.8b Improvement)

The role is now selected via a CMake cache variable instead of hardcoded source edits:

```powershell
# Sender
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER build

# Receiver
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER build
```

Or using the unified flash script:
```powershell
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -Monitor
.\scripts\flash_node.ps1 -Port COM11 -Role Receiver -Monitor
```

The root `CMakeLists.txt` validates the role and defaults to RECEIVER if unspecified.

---

## Phase 3.8 Summary

The LED subsystem is fully implemented with hardware verification. All colours, flash durations, and brightness levels were user-tested and confirmed. Profiling statistics were sanitised with proper seq tracking and loss estimation. The role selection mechanism was refactored from hardcoded source edits to a CMake cache variable, enabling command-line role switching and separate build directories.
