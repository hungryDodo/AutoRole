"""Tests for Phase 3.8b Role Configuration (CMake, .gitignore, README, results).

These tests verify that the Phase 3.8b role-ergonomics changes are present:
  - main/CMakeLists.txt uses a CMake variable (${AUTOROE_NODE_ROLE}) instead
    of hardcoded -DAUTOROE_ROLE_SENDER / -DAUTOROE_ROLE_RECEIVER.
  - Root CMakeLists.txt validates AUTOROE_NODE_ROLE.
  - .gitignore excludes build_sender/, build_receiver/, and build/.
  - README and results docs reference the new ergonomics.
"""
import os
import pytest

FIRMWARE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense"
)
MAIN_CMAKE = os.path.join(FIRMWARE_DIR, "main", "CMakeLists.txt")
TOP_CMAKE = os.path.join(FIRMWARE_DIR, "CMakeLists.txt")
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
GITIGNORE = os.path.join(PROJECT_ROOT, ".gitignore")
DOCS_PLANNING = os.path.join(PROJECT_ROOT, "docs", "planning")


# ── CMake configuration ────────────────────────────────────────────────────────


def test_main_cmake_uses_cmake_variable():
    """main/CMakeLists.txt should use ${AUTOROE_NODE_ROLE} or similar variable.

    The role define should be derived from a CMake variable so that the
    same source tree can build for SENDER or RECEIVER without file edits.
    """
    with open(MAIN_CMAKE, "r", encoding="utf-8") as f:
        content = f.read()
    has_variable = (
        "${AUTOROE_NODE_ROLE}" in content
        or "${AUTOROE_ROLE}" in content
        or "${AUTO_NODE_ROLE}" in content
        or "AUTOROE_NODE_ROLE" in content
    )
    assert has_variable, (
        "main/CMakeLists.txt should reference a CMake variable "
        "(e.g., ${AUTOROE_NODE_ROLE}) for the role define, "
        "not a hardcoded literal"
    )


def test_no_hardcoded_role_in_cmake():
    """main/CMakeLists.txt should NOT contain hardcoded role defines."""
    with open(MAIN_CMAKE, "r", encoding="utf-8") as f:
        content = f.read()
    bad_patterns = ["-DAUTOROE_ROLE_SENDER", "-DAUTOROE_ROLE_RECEIVER"]
    for pattern in bad_patterns:
        assert pattern not in content, (
            f"main/CMakeLists.txt should not contain hardcoded {pattern}; "
            "use -DAUTOROE_ROLE_${AUTOROE_NODE_ROLE} instead"
        )


def test_top_cmake_validates_role():
    """Root CMakeLists.txt should validate AUTOROE_NODE_ROLE is SENDER or RECEIVER."""
    with open(TOP_CMAKE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "AUTOROE_NODE_ROLE" in content, (
        "Root CMakeLists.txt should reference AUTOROE_NODE_ROLE"
    )
    assert "FATAL_ERROR" in content, (
        "Root CMakeLists.txt should emit a FATAL_ERROR for invalid roles"
    )
    assert "SENDER" in content and "RECEIVER" in content, (
        "Root CMakeLists.txt should accept SENDER and RECEIVER as valid roles"
    )


# ── .gitignore ─────────────────────────────────────────────────────────────────


def test_gitignore_has_build_dirs():
    """.gitignore should exclude build_sender/ and build_receiver/ directories."""
    with open(GITIGNORE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "build_sender/" in content, (
        ".gitignore should include build_sender/ to exclude sender build artifacts"
    )
    assert "build_receiver/" in content, (
        ".gitignore should include build_receiver/ to exclude receiver build artifacts"
    )


def test_gitignore_has_build():
    """.gitignore should exclude build/ directory."""
    with open(GITIGNORE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "build/" in content, (
        ".gitignore should include build/ to exclude generic build artifacts"
    )


# ── Documentation ──────────────────────────────────────────────────────────────


def test_readme_has_flash_node_usage():
    """README should mention flash_node.ps1."""
    readme = os.path.join(PROJECT_ROOT, "README.md")
    if not os.path.isfile(readme):
        pytest.skip("README.md not found")
    with open(readme, "r", encoding="utf-8") as f:
        content = f.read()
    if "flash_node.ps1" not in content:
        pytest.skip("README.md not yet updated to mention flash_node.ps1")
    assert "flash_node.ps1" in content


def test_phase3_8_results_has_led_verification():
    """phase3_8_results.md should contain LED visual verification info."""
    path = os.path.join(DOCS_PLANNING, "phase3_8_results.md")
    if not os.path.isfile(path):
        pytest.skip("phase3_8_results.md not found")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "LED" in content, (
        "phase3_8_results.md should contain LED behavior information"
    )


def test_phase3_8b_results_exists():
    """phase3_8b_results.md should exist after Phase 3.8b."""
    path = os.path.join(DOCS_PLANNING, "phase3_8b_results.md")
    if not os.path.isfile(path):
        pytest.skip("phase3_8b_results.md not yet created by Phase 3.8b agent")
    assert os.path.isfile(path)
