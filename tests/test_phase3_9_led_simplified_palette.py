"""Tests for Phase 3.9 simplified LED palette.

Verifies that the firmware LED source uses the simplified palette:
pure RGB colors (blue, green, white, yellow, red), 50ms single pulses
for high-frequency events, no amber/cyan/magenta.
"""

import re
from pathlib import Path

import pytest

LED_SOURCE = (
    Path(__file__).resolve().parent.parent
    / "firmware"
    / "esp32s3_swarmsense"
    / "components"
    / "swarmsense_status_led"
    / "swarmsense_status_led.c"
)


def _read_source() -> str:
    """Read the LED C source with UTF-8 encoding."""
    return LED_SOURCE.read_text("utf-8")


def _get_function_body(source: str, func_name: str) -> str | None:
    """Extract the body (including braces) of a C function by name."""
    idx = source.find(f"void {func_name}(")
    if idx == -1:
        return None
    brace_start = source.find("{", idx)
    if brace_start == -1:
        return None
    depth = 1
    pos = brace_start + 1
    while depth > 0 and pos < len(source):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
        pos += 1
    return source[brace_start:pos]


def _get_pulse_on_ms(source: str, func_name: str) -> int | None:
    """Return the on_ms value from a pulse_pattern() call inside a function."""
    body = _get_function_body(source, func_name)
    if body is None:
        return None
    match = re.search(r"pulse_pattern\s*\(([^)]+)\)", body)
    if match is None:
        return None
    args = [a.strip() for a in match.group(1).split(",")]
    # pulse_pattern(r, g, b, count, on_ms, off_ms)
    if len(args) < 6:
        return None
    try:
        return int(args[4])
    except (ValueError, IndexError):
        return None


def _get_pulse_count(source: str, func_name: str) -> int | None:
    """Return the count value from a pulse_pattern() call inside a function."""
    body = _get_function_body(source, func_name)
    if body is None:
        return None
    match = re.search(r"pulse_pattern\s*\(([^)]+)\)", body)
    if match is None:
        return None
    args = [a.strip() for a in match.group(1).split(",")]
    # pulse_pattern(r, g, b, count, on_ms, off_ms)
    if len(args) < 6:
        return None
    try:
        return int(args[3])
    except (ValueError, IndexError):
        return None


# -- Tests -------------------------------------------------------------------


def test_no_amber_in_core_events():
    """on_recv() does NOT use amber (LED_R_AMBER or 255,128,0)."""
    source = _read_source()
    body = _get_function_body(source, "swarmsense_status_led_on_recv")
    assert body is not None, "on_recv function not found"
    assert "LED_R_AMBER" not in body, "on_recv should not reference LED_R_AMBER"
    assert "255, 128, 0" not in body, "on_recv should not use amber RGB"


def test_no_magenta_in_core_events():
    """Phase 3.9b: ROUTE uses magenta (allowed). Verify on_send/on_recv do NOT use magenta."""
    source = _read_source()
    body_s = _get_function_body(source, "swarmsense_status_led_on_send")
    assert body_s is not None, "on_send function not found"
    assert "LED_R_MAGENTA" not in body_s, "on_send should not reference LED_R_MAGENTA"

    body_r = _get_function_body(source, "swarmsense_status_led_on_recv")
    assert body_r is not None, "on_recv function not found"
    assert "LED_R_MAGENTA" not in body_r, "on_recv should not reference LED_R_MAGENTA"


def test_no_cyan_in_core_events():
    """No cyan color (0,255,255) used anywhere in the LED source."""
    source = _read_source()
    assert "LED_R_CYAN" not in source, "no cyan constant should be defined"
    assert "0, 255, 255" not in source, "no cyan RGB should be present"


def test_recv_is_green():
    """on_recv() uses green."""
    source = _read_source()
    body = _get_function_body(source, "swarmsense_status_led_on_recv")
    assert body is not None, "on_recv function not found"
    assert "GREEN" in body, "on_recv should use a green color constant"


def test_route_is_magenta():
    """Phase 3.9b: on_router_select() uses magenta (LED_R_MAGENTA)."""
    source = _read_source()
    body = _get_function_body(source, "swarmsense_status_led_on_router_select")
    assert body is not None, "on_router_select function not found"
    assert "MAGENTA" in body, "on_router_select should use a magenta color constant"


def test_single_pulse_50ms_for_high_freq():
    """on_send/on_recv/on_router_select use 50ms (not 100ms or more)."""
    source = _read_source()
    for func in [
        "swarmsense_status_led_on_send",
        "swarmsense_status_led_on_recv",
        "swarmsense_status_led_on_router_select",
    ]:
        on_ms = _get_pulse_on_ms(source, func)
        assert on_ms is not None, f"{func}: could not read on_ms from pulse_pattern()"
        assert on_ms == 50, f"{func} should use 50ms pulse, got {on_ms}ms"


def test_no_double_pulse_for_normal_events():
    """on_send, on_recv, on_router_select use single pulse only (count=1)."""
    source = _read_source()
    for func in [
        "swarmsense_status_led_on_send",
        "swarmsense_status_led_on_recv",
        "swarmsense_status_led_on_router_select",
    ]:
        count = _get_pulse_count(source, func)
        assert count is not None, f"{func}: could not read count from pulse_pattern()"
        assert count == 1, f"{func} should use count=1, got count={count}"


def test_warn_is_single_not_double():
    """on_warn uses single pulse (count=1)."""
    source = _read_source()
    count = _get_pulse_count(source, "swarmsense_status_led_on_warn")
    assert count is not None, "on_warn: could not read count from pulse_pattern()"
    assert count == 1, f"on_warn should use single pulse (count=1), got count={count}"


def test_color_constants_still_defined():
    """Color constants file still has #define LED_R_BLUE etc."""
    source = _read_source()
    expected_constants = [
        "#define LED_R_BLUE",
        "#define LED_R_RED",
        "#define LED_R_YELLOW",
        "#define LED_R_WHITE",
        "#define LED_R_OFF",
    ]
    for const in expected_constants:
        assert const in source, f"Missing color constant definition: {const}"
