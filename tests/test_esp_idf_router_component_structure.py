"""Tests for ESP-IDF component structure (Phase 3.2)."""
from __future__ import annotations

from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_esp_idf_project_cmake_exists():
    """firmware/esp32s3_swarmsense/CMakeLists.txt exists."""
    cmake = ROOT / "firmware" / "esp32s3_swarmsense" / "CMakeLists.txt"
    assert cmake.exists(), f"ESP-IDF project CMakeLists.txt not found at {cmake}"

def test_swarmsense_router_header_exists():
    """components/swarmsense_router/include/swarmsense_router.h exists."""
    header = ROOT / "firmware" / "esp32s3_swarmsense" / "components" / "swarmsense_router" / "include" / "swarmsense_router.h"
    assert header.exists(), f"swarmsense_router.h not found at {header}"

def test_swarmsense_protocol_header_exists():
    """components/swarmsense_protocol/include/swarmsense_protocol.h exists."""
    header = ROOT / "firmware" / "esp32s3_swarmsense" / "components" / "swarmsense_protocol" / "include" / "swarmsense_protocol.h"
    assert header.exists(), f"swarmsense_protocol.h not found at {header}"

def test_app_main_exists():
    """main/app_main.c exists."""
    app_main = ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "app_main.c"
    assert app_main.exists(), f"app_main.c not found at {app_main}"

def test_router_component_cmakelists_references_components():
    """CMakeLists.txt in router component references components correctly."""
    cmake = ROOT / "firmware" / "esp32s3_swarmsense" / "components" / "swarmsense_router" / "CMakeLists.txt"
    assert cmake.exists()
    content = cmake.read_text()
    assert "swarmsense_router.c" in content or "SRCS" in content

def test_no_external_dataset_references():
    """ESP-IDF component files don't reference root datasets/."""
    import subprocess
    result = subprocess.run(
        ["grep", "-r", "-l", "datasets/",
         "firmware/esp32s3_swarmsense/components/",
         "firmware/esp32s3_swarmsense/main/"],
        cwd=ROOT,
        capture_output=True,
        text=True
    )
    assert result.returncode != 0, f"Found datasets/ reference in ESP-IDF files: {result.stdout}"

def test_no_hardcoded_absolute_paths():
    """ESP-IDF source files don't have hardcoded absolute paths."""
    import subprocess
    result = subprocess.run(
        ["grep", "-r", "--exclude-dir=build",
         "-E", "^[[:space:]]*/[a-z]",
         "firmware/esp32s3_swarmsense/"],
        cwd=ROOT,
        capture_output=True,
        text=True
    )
    assert result.returncode != 0, f"Found absolute paths in ESP-IDF files: {result.stdout}"
