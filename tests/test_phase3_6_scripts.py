"""Tests for Phase 3.6 PowerShell flash/monitor scripts existence and structure."""
import os
import pytest

SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense", "scripts"
)

EXPECTED_SCRIPTS = [
    "list_ports.ps1",
    "flash_sender.ps1",
    "flash_receiver.ps1",
    "monitor.ps1",
]


@pytest.mark.parametrize("script_name", EXPECTED_SCRIPTS)
def test_script_exists(script_name):
    path = os.path.join(SCRIPTS_DIR, script_name)
    assert os.path.isfile(path), f"Missing script: {path}"


def test_scripts_directory_exists():
    assert os.path.isdir(SCRIPTS_DIR), f"Missing scripts directory: {SCRIPTS_DIR}"


def test_flash_sender_accepts_port_param():
    path = os.path.join(SCRIPTS_DIR, "flash_sender.ps1")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "-Port" in content, "flash_sender.ps1 should accept -Port parameter"


def test_flash_receiver_accepts_port_param():
    path = os.path.join(SCRIPTS_DIR, "flash_receiver.ps1")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "-Port" in content, "flash_receiver.ps1 should accept -Port parameter"


def test_monitor_accepts_port_param():
    path = os.path.join(SCRIPTS_DIR, "monitor.ps1")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "-Port" in content, "monitor.ps1 should accept -Port parameter"


def test_list_ports_no_hardcoded_ports():
    path = os.path.join(SCRIPTS_DIR, "list_ports.ps1")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Should not hardcode COM8/COM10/COM11
    for port in ["COM8", "COM10", "COM11"]:
        assert port not in content, f"list_ports.ps1 should not hardcode {port}"


def test_no_hardcoded_paths_in_scripts():
    """Scripts should not contain hardcoded user paths."""
    for script_name in EXPECTED_SCRIPTS:
        path = os.path.join(SCRIPTS_DIR, script_name)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "C:\\Users\\grwn" not in content, f"{script_name} contains hardcoded path"
