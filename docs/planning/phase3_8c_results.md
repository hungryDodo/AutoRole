# Phase 3.8c Results — LED Palette Refactor

## 1. Why modify the palette?

The original palette used **blue for SEND, green for RECV, and cyan for ROUTE**. These three colours all sit in the 470--520 nm range and are difficult to distinguish at a glance, especially on a small WS2812 LED under dim lighting or at a distance. The problem was most acute during two-node profiling where the operator could not tell whether a flash was a send, receive, or route event.

## 2. New colour mapping

| Event | Old colour | New colour | Rationale |
|-------|-----------|------------|-----------|
| SEND | Blue (0,0,255) | Blue (0,0,255) | Kept — blue is universally distinguishable |
| RECV | Green (0,255,0) | Amber (255,128,0) | Amber provides luminance + chromaticity contrast from blue |
| ROUTE | Cyan (0,255,255) | Magenta (255,0,255) | Magenta is distinct from both blue and amber |
| PASS | Green (0,255,0) | Dim green (0,64,0) | Reduced brightness for steady-state OK signal |

The three core transient colours (blue / amber / magenta) are separated by roughly 120 degrees in hue, ensuring unambiguous visual identification.

## 3. Forbidden adjacent pairs documented

The palette spec (`docs/planning/phase3_8c_led_palette_spec.md`) documents the following prohibited transitions:

- blue -> cyan (banned)
- cyan -> green (banned)
- green -> yellow (banned)
- red -> orange (banned)
- purple -> blue (banned)

These ensure that any two events that may occur consecutively are visually distinct.

## 4. Build result

**TBD** — Build not yet executed. Must be done on real ESP-IDF toolchain with both `build_sender` and `build_receiver` targets.

## 5. Test result

**All 12 tests PASS** (2026-05-01). The led-palette-agent had already updated the C source with named colour constants (`LED_R_BLUE`, `LED_R_AMBER`, `LED_R_MAGENTA`), converted flash helpers from raw RGB to `pulse_pattern()` calls, and switched RECV to amber and ROUTE to magenta.

| Test | Result | Notes |
|------|--------|-------|
| `test_palette_doc_exists` | PASS | Spec doc exists at `docs/planning/phase3_8c_led_palette_spec.md` |
| `test_recv_color_not_green` | PASS | on_recv uses amber constants, no GREEN reference |
| `test_recv_color_is_amber` | PASS | LED_R_AMBER referenced in on_recv and STATE_RECV |
| `test_route_color_not_cyan` | PASS | on_router_select uses magenta, no cyan |
| `test_route_color_is_magenta` | PASS | LED_R_MAGENTA referenced in on_router_select and STATE_ROUTING |
| `test_color_constants_defined` | PASS | LED_R_BLUE, LED_R_AMBER, LED_R_MAGENTA all #defined |
| `test_no_rgb_literal_in_flash_helpers` | PASS | All helpers use `pulse_pattern()` with constants |
| `test_banned_adjacent_pair_blue_cyan` | PASS | Spec document lists blue-cyan as banned |
| `test_banned_adjacent_pair_cyan_green` | PASS | Spec document lists cyan-green as banned |
| `test_readme_has_led_semantics_table` | PASS | README has Status LED table |
| `test_send_is_blue_pulse` | PASS | on_send uses LED_R_BLUE with count=1 |
| `test_router_is_magenta_double` | PASS | on_router_select uses LED_R_MAGENTA with count=2 |

## 6. Real board verification status

**TBD** — Requires a two-node ESP32-S3 setup with sender and receiver firmware flashed with the updated palette.

## 7. Current limitations

1. Build not yet verified with the updated palette constants (requires ESP-IDF toolchain).
2. Real board verification pending: must confirm SEND=blue, RECV=amber, ROUTE=magenta are clearly distinguishable on the actual WS2812 LED.
3. Only GPIO 38 has been verified; other boards may use different GPIOs.
4. The `pulse_pattern()` function and `swarmsense_status_led_on_warn()` are new API additions that need build verification.

## 8. Next phase recommendation

1. Rebuild both sender and receiver firmware with the updated palette.
2. Run the Phase 3.8c test suite (12 tests) as a pre-commit gate.
3. Verify on real hardware that SEND=blue, RECV=amber, ROUTE=magenta are clearly distinguishable under typical indoor lighting.
4. Update the PROGRESS.md and findings.md with build and verification results.
5. Proceed to Phase 3.9 (as defined in PLAN.md).
