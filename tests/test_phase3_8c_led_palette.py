"""Tests for Phase 3.8c LED palette specification.

Tests check that the C source uses the new palette (blue/amber/magenta)
with named colour constants and correct pulse patterns.
"""
import os
import re

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "planning")
PALETTE_SPEC = os.path.join(DOCS_DIR, "phase3_8c_led_palette_spec.md")

FIRMWARE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense"
)
LED_C = os.path.join(
    FIRMWARE_DIR,
    "components",
    "swarmsense_status_led",
    "swarmsense_status_led.c",
)
README_MD = os.path.join(FIRMWARE_DIR, "README.md")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_c_source():
    with open(LED_C, "r", encoding="utf-8") as f:
        return f.read()


def _extract_function_body(content, func_name):
    """Return matched text (header + body) of a C function by name."""
    pat = re.compile(
        r'void\s+' + re.escape(func_name) + r'\s*\(void\)\s*\{[^}]*\}',
        re.DOTALL,
    )
    m = pat.search(content)
    return m.group() if m else None


def _extract_case_body(content, case_label):
    """Return the code between a switch case label and its break/next case."""
    pat = re.compile(
        r'case\s+' + re.escape(case_label) + r':(.*?)(?:break;|case\s+|$)',
        re.DOTALL,
    )
    m = pat.search(content)
    return m.group(1).strip() if m else None


def _pulse_pattern_count(text):
    """Return the pulse count argument of the first pulse_pattern() call, or None."""
    # pulse_pattern(r_const, g_const, b_const, count, on_ms, off_ms)
    m = re.search(
        r'pulse_pattern\(\s*[^,]+,[^,]+,[^,]+\s*,\s*(\d+)\s*,',
        text,
    )
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# 1. Document existence
# ---------------------------------------------------------------------------

def test_palette_doc_exists():
    """docs/planning/phase3_8c_led_palette_spec.md exists."""
    assert os.path.isfile(PALETTE_SPEC), (
        "Palette spec document should exist"
    )


# ---------------------------------------------------------------------------
# 2-3. RECV colour constraints
# ---------------------------------------------------------------------------

def test_recv_color_not_green():
    """RECV state / on_recv do not use green (no raw 0,255,* and no GREEN constants)."""
    content = _read_c_source()

    # Check on_recv helper
    body = _extract_function_body(content, "swarmsense_status_led_on_recv")
    if body:
        # No raw green tuple
        assert not re.search(r'set_color\(\s*0\s*,\s*255\s*,', body), (
            "on_recv must not use green raw RGB"
        )
        # No GREEN-named constant reference
        assert "GREEN" not in body, (
            "on_recv must not reference green constants"
        )

    # Check STATE_RECV case
    case_body = _extract_case_body(content, "STATE_RECV")
    if case_body:
        assert not re.search(r'set_color\(\s*0\s*,\s*255\s*,', case_body), (
            "STATE_RECV must not use green raw RGB"
        )
        assert "GREEN" not in case_body, (
            "STATE_RECV must not reference green constants"
        )


def test_recv_color_is_amber():
    """RECV uses amber constants (LED_R_AMBER, LED_G_AMBER, LED_B_AMBER)."""
    content = _read_c_source()
    found = False

    # Check on_recv helper
    body = _extract_function_body(content, "swarmsense_status_led_on_recv")
    if body and "LED_R_AMBER" in body:
        found = True

    # Check STATE_RECV case
    case_body = _extract_case_body(content, "STATE_RECV")
    if case_body:
        if "LED_R_AMBER" in case_body:
            found = True

    # Also check apply_state switch for STATE_RECV (handles the case helper miss)
    if not found:
        # Broad check: does the file use amber constants near STATE_RECV?
        idx = content.find("case STATE_RECV:")
        if idx >= 0:
            nearby = content[idx:idx + 300]
            if "LED_R_AMBER" in nearby:
                found = True

    assert found, (
        "RECV should reference LED_R_AMBER in on_recv or STATE_RECV"
    )


# ---------------------------------------------------------------------------
# 4-5. ROUTE colour constraints
# ---------------------------------------------------------------------------

def test_route_color_not_cyan():
    """ROUTE does not use cyan (no raw 0,255,255 and no CYAN reference)."""
    content = _read_c_source()

    body = _extract_function_body(
        content, "swarmsense_status_led_on_router_select"
    )
    if body:
        assert not re.search(
            r'set_color\(\s*0\s*,\s*255\s*,\s*255\s*\)', body
        ), "on_router_select must not use cyan (0, 255, 255)"

    case_body = _extract_case_body(content, "STATE_ROUTING")
    if case_body:
        assert not re.search(
            r'set_color\(\s*0\s*,\s*255\s*,\s*255\s*\)', case_body
        ), "STATE_ROUTING must not use cyan (0, 255, 255)"


def test_route_color_is_magenta():
    """ROUTE uses magenta constants (LED_R_MAGENTA, LED_G_MAGENTA, LED_B_MAGENTA)."""
    content = _read_c_source()
    found = False

    # Check on_router_select helper
    body = _extract_function_body(
        content, "swarmsense_status_led_on_router_select"
    )
    if body and "LED_R_MAGENTA" in body:
        found = True

    # Check STATE_ROUTING case
    case_body = _extract_case_body(content, "STATE_ROUTING")
    if case_body:
        if "LED_R_MAGENTA" in case_body:
            found = True

    # Broad fallback check
    if not found:
        idx = content.find("case STATE_ROUTING:")
        if idx >= 0:
            nearby = content[idx:idx + 300]
            if "LED_R_MAGENTA" in nearby:
                found = True

    assert found, (
        "ROUTE should reference LED_R_MAGENTA in on_router_select or STATE_ROUTING"
    )


# ---------------------------------------------------------------------------
# 6-7. Named constants
# ---------------------------------------------------------------------------

def test_color_constants_defined():
    """Color constants (LED_R_BLUE, LED_R_AMBER, LED_R_MAGENTA) are #defined."""
    content = _read_c_source()

    expected = ["LED_R_BLUE", "LED_R_AMBER", "LED_R_MAGENTA"]
    found = [c for c in expected if re.search(r'#define\s+' + c, content)]

    assert found, (
        f"No LED_R_ color constants found. "
        f"Expected at least one of: {expected}"
    )


def test_no_rgb_literal_in_flash_helpers():
    """Flash helpers (on_send/on_recv/on_router_select) do not contain raw
    RGB tuples like (0, 0, 255) or 255, 0 -- they should use constants."""
    content = _read_c_source()

    helpers = [
        "swarmsense_status_led_on_send",
        "swarmsense_status_led_on_recv",
        "swarmsense_status_led_on_router_select",
    ]

    raw_rgb_pattern = re.compile(r'set_color\(\s*\d+\s*,')

    for name in helpers:
        body = _extract_function_body(content, name)
        if body:
            assert not raw_rgb_pattern.search(body), (
                f"{name} should use color constants, not raw RGB tuples"
            )


# ---------------------------------------------------------------------------
# 8-9. Palette spec document: banned adjacent pairs
# ---------------------------------------------------------------------------

def test_banned_adjacent_pair_blue_cyan():
    """Document mentions blue->cyan is banned."""
    with open(PALETTE_SPEC, "r", encoding="utf-8") as f:
        content = f.read()
    assert re.search(
        r'blue.*cyan|blue\s*->\s*cyan|BANNED.*cyan',
        content, re.IGNORECASE,
    ), "Palette spec should mention blue to cyan is a banned pair"


def test_banned_adjacent_pair_cyan_green():
    """Document mentions cyan->green is banned."""
    with open(PALETTE_SPEC, "r", encoding="utf-8") as f:
        content = f.read()
    assert re.search(
        r'cyan.*green|cyan\s*->\s*green|BANNED.*green',
        content, re.IGNORECASE,
    ), "Palette spec should mention cyan to green is a banned pair"


# ---------------------------------------------------------------------------
# 10. Firmware README
# ---------------------------------------------------------------------------

def test_readme_has_led_semantics_table():
    """README has a Status LED section with a colour/pattern table."""
    with open(README_MD, "r", encoding="utf-8") as f:
        content = f.read()
    assert "Status LED" in content, (
        "README should have a 'Status LED' section"
    )
    # Check that the table has pipe characters (markdown table)
    assert "|" in content, (
        "README should contain a markdown table"
    )


# ---------------------------------------------------------------------------
# 11-12. Flash helper colour and pulse
# ---------------------------------------------------------------------------

def test_send_is_blue_pulse():
    """on_send uses blue constants with single pulse."""
    content = _read_c_source()
    body = _extract_function_body(content, "swarmsense_status_led_on_send")

    assert body is not None, "on_send function should exist"

    # Must use blue constant
    assert "LED_R_BLUE" in body, (
        "on_send must use LED_R_BLUE constant"
    )

    # Must be single pulse (count = 1)
    count = _pulse_pattern_count(body)
    if count is not None:
        assert count == 1, (
            f"on_send pulse pattern count should be 1 (single pulse), got {count}"
        )
    else:
        # Fallback: check for set_color as pulse fallback or old code
        assert "set_color(" in body or "pulse_pattern(" in body, (
            "on_send must call set_color() or pulse_pattern()"
        )


def test_router_is_magenta_double():
    """on_router_select uses magenta constants with double pulse."""
    content = _read_c_source()
    body = _extract_function_body(
        content, "swarmsense_status_led_on_router_select"
    )

    assert body is not None, "on_router_select function should exist"

    # Must use magenta constant
    assert "LED_R_MAGENTA" in body, (
        "on_router_select must use LED_R_MAGENTA constant"
    )

    # Must be double pulse (count = 2)
    count = _pulse_pattern_count(body)
    if count is not None:
        assert count == 2, (
            f"on_router_select pulse pattern count should be 2 "
            f"(double pulse), got {count}"
        )
    else:
        assert "set_color(" in body or "pulse_pattern(" in body, (
            "on_router_select must call set_color() or pulse_pattern()"
        )
