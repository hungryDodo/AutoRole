"""Smoke test for C router code compilation.

Checks that gcc is available and that the C router code compiles
and passes basic tests via `make test` in host_smoke directory.
"""

import subprocess
import pytest


def test_gcc_available():
    """Check that gcc is available on this system."""
    result = subprocess.run(
        ["gcc", "--version"],
        capture_output=True,
        text=True
    )
    # If gcc is not found, this will fail with returncode != 0
    assert result.returncode == 0, "gcc not found or not functional"


def test_c_smoke_make_test():
    """Run make test in host_smoke directory if gcc is available."""
    result = subprocess.run(
        ["gcc", "--version"],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        pytest.skip("gcc not available")

    smoke_dir = "swarm_sense/export/router/host_smoke"

    make_result = subprocess.run(
        ["make", "test"],
        cwd=smoke_dir,
        capture_output=True,
        text=True
    )

    # Check that the command succeeded
    assert make_result.returncode == 0, (
        f"make test failed in {smoke_dir}\n"
        f"stdout: {make_result.stdout}\n"
        f"stderr: {make_result.stderr}"
    )

    # Check that output contains "passed"
    assert "passed" in make_result.stdout.lower(), (
        f"Expected 'passed' in make test output\n"
        f"stdout: {make_result.stdout}\n"
        f"stderr: {make_result.stderr}"
    )
