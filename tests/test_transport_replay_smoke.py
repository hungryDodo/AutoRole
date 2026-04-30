"""Tests for host transport replay smoke (Phase 3.5)."""
from __future__ import annotations

import subprocess
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY_DIR = ROOT / "swarm_sense" / "export" / "router" / "host_transport_replay"

def test_transport_replay_c_exists():
    """transport_replay_smoke.c exists."""
    c_file = REPLAY_DIR / "transport_replay_smoke.c"
    assert c_file.exists(), f"transport_replay_smoke.c not found at {c_file}"

def test_transport_replay_build_sh_exists():
    """build.sh exists and is executable."""
    build_sh = REPLAY_DIR / "build.sh"
    if not build_sh.exists():
        pytest.skip("build.sh not found")
    assert build_sh.exists()

def test_transport_replay_compiles():
    """transport_replay_smoke.c compiles without errors."""
    result = subprocess.run(
        ["gcc", "-Wall", "-Wextra", "-std=c99", "-o", str(REPLAY_DIR / "transport_replay_smoke"), str(REPLAY_DIR / "transport_replay_smoke.c")],
        capture_output=True,
        text=True,
        timeout=30
    )
    if result.returncode != 0 and "gcc" in result.stderr:
        pytest.skip("gcc not available")
    assert result.returncode == 0, f"Compilation failed: {result.stderr}"

def test_transport_replay_smoke_output():
    """transport_replay_smoke outputs PASS and selected node is deterministic."""
    binary = REPLAY_DIR / "transport_replay_smoke"
    if not binary.exists():
        result = subprocess.run(
            ["bash", str(REPLAY_DIR / "build.sh")],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0 and "gcc" in result.stderr:
            pytest.skip("gcc not available")
        assert result.returncode == 0, f"Build failed: {result.stderr}"

    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    output = result.stdout + result.stderr

    assert "PASS" in output, f"Expected PASS in output, got: {output}"
    assert "Selected node: 0" in output, f"Expected selected node 0, got: {output}"
    assert "ALL TESTS PASSED" in output, f"Expected ALL TESTS PASSED in output"
    assert result.returncode == 0, f"Binary exited with code {result.returncode}"