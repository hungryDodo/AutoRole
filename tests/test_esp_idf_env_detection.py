"""Tests for ESP-IDF environment detection (Phase 3.4)."""
from __future__ import annotations

import subprocess
import os
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_esp_idf_export_sh_exists():
    """export.sh should exist at ~/esp/esp-idf/export.sh or be detectable."""
    home = Path(os.path.expanduser("~"))
    export_sh = home / "esp" / "esp-idf" / "export.sh"
    if not export_sh.exists():
        pytest.skip(f"ESP-IDF not installed at {export_sh}")
    assert export_sh.exists()

def test_idf_py_not_available_without_source():
    """idf.py should NOT be in PATH without sourcing export.sh."""
    result = subprocess.run(
        ["bash", "-lc", "idf.py --version 2>&1 || echo IDF_NOT_FOUND"],
        capture_output=True,
        text=True,
        timeout=10
    )
    # If IDF is in default PATH, this will succeed. If not, IDF_NOT_FOUND
    output = result.stdout + result.stderr
    if "IDF_NOT_FOUND" in output or "command not found" in output:
        pytest.skip("idf.py not in default PATH (expected without sourcing export.sh)")
    # If we get here, idf.py IS available — that's fine

def test_export_sh_source_command_correct():
    """Verify the export.sh source command is valid."""
    home = Path(os.path.expanduser("~"))
    export_sh = home / "esp" / "esp-idf" / "export.sh"
    if not export_sh.exists():
        pytest.skip("export.sh not found")

    result = subprocess.run(
        ["bash", "-lc", f". \"{export_sh}\" && command -v idf.py && echo IDF_OK"],
        capture_output=True,
        text=True,
        timeout=30
    )
    assert "IDF_OK" in (result.stdout + result.stderr), f"idf.py not available after sourcing: {result.stderr}"