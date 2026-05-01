"""Tests for Phase 3.9 profiling scripts.

Verifies that the multi-rate and payload profiling scripts exist,
use parameterized COM ports (not hardcoded COM8/COM11), and
support configurable intervals.
"""

import re
from pathlib import Path

import pytest

SCRIPTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "firmware"
    / "esp32s3_swarmsense"
    / "scripts"
)


def _read_script(name: str) -> str:
    """Read a PowerShell script with UTF-8 encoding."""
    path = SCRIPTS_DIR / name
    return path.read_text("utf-8")


# -- Tests -------------------------------------------------------------------


def test_multirate_script_exists():
    """run_multirate_profile.ps1 exists."""
    path = SCRIPTS_DIR / "run_multirate_profile.ps1"
    assert path.exists(), f"Missing required script: run_multirate_profile.ps1"


def test_payload_script_exists():
    """run_payload_profile.ps1 exists."""
    path = SCRIPTS_DIR / "run_payload_profile.ps1"
    assert path.exists(), f"Missing required script: run_payload_profile.ps1"


def test_multirate_no_hardcoded_ports():
    """run_multirate_profile.ps1 uses parameters, not hardcoded COM8/COM11."""
    path = SCRIPTS_DIR / "run_multirate_profile.ps1"
    assert path.exists(), "run_multirate_profile.ps1 not found"
    content = _read_script("run_multirate_profile.ps1")
    # Script must use parameter variables for ports
    assert "$SenderPort" in content, "Script should use $SenderPort parameter"
    assert "$ReceiverPort" in content, "Script should use $ReceiverPort parameter"
    # The param() block defaults must NOT hardcode COM8/COM11
    param_match = re.search(r"param\s*\(([^)]+)\)", content, re.DOTALL)
    assert param_match is not None, "Script should have param() block"
    param_body = param_match.group(1)
    assert "COM8" not in param_body, "Param defaults should not hardcode COM8"
    assert "COM11" not in param_body, "Param defaults should not hardcode COM11"


def test_payload_no_hardcoded_ports():
    """run_payload_profile.ps1 uses parameters, not hardcoded COM8/COM11."""
    path = SCRIPTS_DIR / "run_payload_profile.ps1"
    assert path.exists(), "run_payload_profile.ps1 not found"
    content = _read_script("run_payload_profile.ps1")
    # Script must use parameter variables for ports
    assert "$SenderPort" in content, "Script should use $SenderPort parameter"
    assert "$ReceiverPort" in content, "Script should use $ReceiverPort parameter"
    param_match = re.search(r"param\s*\(([^)]+)\)", content, re.DOTALL)
    assert param_match is not None, "Script should have param() block"
    param_body = param_match.group(1)
    assert "COM8" not in param_body, "Param defaults should not hardcode COM8"
    assert "COM11" not in param_body, "Param defaults should not hardcode COM11"


def test_multirate_has_intervals_param():
    """run_multirate_profile.ps1 has -IntervalsMs parameter."""
    path = SCRIPTS_DIR / "run_multirate_profile.ps1"
    assert path.exists(), "run_multirate_profile.ps1 not found"
    content = _read_script("run_multirate_profile.ps1")
    assert "IntervalsMs" in content, "Script should have -IntervalsMs parameter"
