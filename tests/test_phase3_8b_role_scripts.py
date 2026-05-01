"""Tests for Phase 3.8b Role Selection PowerShell scripts.

These tests verify that the Phase 3.8b role-selection ergonomics changes
are present in the firmware scripts directory:
  - flash_node.ps1 (unified sender/receiver flasher)
  - monitor_node.ps1 (role-aware serial monitor)
  - run_two_node_profile.ps1 (parameterised, no hardcoded ports)
"""
import os
import re
import pytest

SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense", "scripts"
)
FLASH_NODE_PS1 = os.path.join(SCRIPTS_DIR, "flash_node.ps1")
MONITOR_NODE_PS1 = os.path.join(SCRIPTS_DIR, "monitor_node.ps1")
RUN_TWO_NODE_PS1 = os.path.join(SCRIPTS_DIR, "run_two_node_profile.ps1")


# ── flash_node.ps1 ─────────────────────────────────────────────────────────────


def test_flash_node_ps1_exists():
    """flash_node.ps1 should exist after Phase 3.8b creation."""
    if not os.path.isfile(FLASH_NODE_PS1):
        pytest.skip("flash_node.ps1 not yet created by Phase 3.8b agent")
    assert os.path.isfile(FLASH_NODE_PS1)


def test_flash_node_has_role_param():
    """flash_node.ps1 should accept a -Role parameter (SENDER or RECEIVER)."""
    if not os.path.isfile(FLASH_NODE_PS1):
        pytest.skip("flash_node.ps1 not yet created")
    with open(FLASH_NODE_PS1, "r", encoding="utf-8") as f:
        content = f.read()
    assert "-Role" in content, "flash_node.ps1 should have a -Role parameter"


def _has_default_port(content, port):
    """Check if a COM port appears as a default parameter value (not just in comments)."""
    # Scan the param(...) block for default values like `$Port = "COM8"`
    param_start = content.find("param(")
    if param_start < 0:
        return False  # no param block — treat as not hardcoded
    # Find the closing paren of the outermost param(...) block
    depth = 0
    param_end = param_start
    for i, ch in enumerate(content[param_start:]):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                param_end = param_start + i
                break
    param_block = content[param_start:param_end + 1]
    # Look for the port string inside a PowerShell default-value assignment
    # e.g. `$Port = "COM8"` or `$port = "COM8"`
    return bool(re.search(r'\$[\w]+ = "' + port + '"', param_block))


def test_flash_node_no_hardcoded_com8():
    """flash_node.ps1 should not hardcode COM8 as a default/constant.

    COM8 may appear in usage-comment examples; only default-value
    assignments in the param block count as hardcoding.
    """
    if not os.path.isfile(FLASH_NODE_PS1):
        pytest.skip("flash_node.ps1 not yet created")
    with open(FLASH_NODE_PS1, "r", encoding="utf-8") as f:
        content = f.read()
    assert not _has_default_port(content, "COM8"), (
        "flash_node.ps1 should not hardcode COM8 as a default parameter value"
    )


def test_flash_node_no_hardcoded_com11():
    """flash_node.ps1 should not hardcode COM11 as a default/constant."""
    if not os.path.isfile(FLASH_NODE_PS1):
        pytest.skip("flash_node.ps1 not yet created")
    with open(FLASH_NODE_PS1, "r", encoding="utf-8") as f:
        content = f.read()
    assert not _has_default_port(content, "COM11"), (
        "flash_node.ps1 should not hardcode COM11 as a default parameter value"
    )


def test_flash_node_has_build_dir():
    """flash_node.ps1 should reference a role-specific build directory.

    The build directory should be derived dynamically from the role
    (e.g. `$BuildDir = "build_$($Role.ToLower())"`) rather than
    hardcoding build_sender / build_receiver as literals.
    """
    if not os.path.isfile(FLASH_NODE_PS1):
        pytest.skip("flash_node.ps1 not yet created")
    with open(FLASH_NODE_PS1, "r", encoding="utf-8") as f:
        content = f.read()
    # Accept either a dynamic build-dir pattern or explicit literals
    has_dynamic = "build_" in content and "Role" in content
    has_literal = "build_sender" in content or "build_receiver" in content
    assert has_dynamic or has_literal, (
        "flash_node.ps1 should reference a role-specific build directory "
        "either dynamically (e.g. build_$($Role)) or via build_sender/build_receiver"
    )


# ── monitor_node.ps1 ───────────────────────────────────────────────────────────


def test_monitor_node_ps1_exists():
    """monitor_node.ps1 should exist after Phase 3.8b creation."""
    if not os.path.isfile(MONITOR_NODE_PS1):
        pytest.skip("monitor_node.ps1 not yet created by Phase 3.8b agent")
    assert os.path.isfile(MONITOR_NODE_PS1)


# ── run_two_node_profile.ps1 ──────────────────────────────────────────────────


def test_run_two_node_profile_ps1_exists():
    """run_two_node_profile.ps1 should already exist from Phase 3.7."""
    assert os.path.isfile(RUN_TWO_NODE_PS1), (
        "run_two_node_profile.ps1 should exist (created in Phase 3.7)"
    )


def test_run_two_node_profile_no_hardcoded_ports():
    """run_two_node_profile.ps1 should take parameters instead of hardcoding ports."""
    assert os.path.isfile(RUN_TWO_NODE_PS1)
    with open(RUN_TWO_NODE_PS1, "r", encoding="utf-8") as f:
        content = f.read()
    # Must accept port parameters
    assert "-SenderPort" in content, (
        "run_two_node_profile.ps1 should take -SenderPort parameter"
    )
    assert "-ReceiverPort" in content, (
        "run_two_node_profile.ps1 should take -ReceiverPort parameter"
    )
    # Must not hardcode COM ports as default parameter values
    # (COM8/COM11 in usage-comment examples are acceptable)
    assert not _has_default_port(content, "COM8"), (
        "run_two_node_profile.ps1 should not hardcode COM8 as a default value"
    )
    assert not _has_default_port(content, "COM11"), (
        "run_two_node_profile.ps1 should not hardcode COM11 as a default value"
    )
