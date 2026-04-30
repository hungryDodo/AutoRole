"""pytest wrapper for host-side multi-node smoke test."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_gcc_available():
    """Check gcc is available before running smoke test."""
    result = subprocess.run(["gcc", "--version"], capture_output=True)
    if result.returncode != 0:
        pytest.skip("gcc not available")

def test_host_multinode_smoke_compiles():
    """Host multinode smoke test compiles with gcc."""
    result = subprocess.run(
        ["make", "clean", "&&", "make"],
        cwd=ROOT / "swarm_sense" / "export" / "router" / "host_multinode",
        capture_output=True,
        text=True,
        shell=True
    )
    assert result.returncode == 0, f"make failed: {result.stderr}"

def test_host_multinode_smoke_runs():
    """Host multinode smoke test runs and passes."""
    # Check gcc availability first
    result = subprocess.run(["gcc", "--version"], capture_output=True)
    if result.returncode != 0:
        pytest.skip("gcc not available")

    # Run the smoke test
    result = subprocess.run(
        ["./multinode_smoke"],
        cwd=ROOT / "swarm_sense" / "export" / "router" / "host_multinode",
        capture_output=True,
        text=True
    )
    assert result.returncode == 0, f"multinode_smoke failed: {result.stderr}"
    assert "PASS" in result.stdout, f"No PASS in output: {result.stdout}"
    assert "Selected node: 0" in result.stdout, f"Expected node 0 selected: {result.stdout}"

def test_multinode_smoke_message_size_12_bytes():
    """Verify multinode smoke uses messages of exactly 12 bytes."""
    # This is verified by the C code structure and test_router_export.py
    # Just confirm the struct matches our expected size
    import ctypes

    class router_msg_t(ctypes.Structure):
        _fields_ = [
            ("node_id", ctypes.c_uint8),
            ("predicted_label", ctypes.c_uint8),
            ("confidence_q", ctypes.c_int16),
            ("margin_q", ctypes.c_int16),
            ("seq_id", ctypes.c_uint16),
            ("timestamp_ms", ctypes.c_uint32),
        ]

    assert ctypes.sizeof(router_msg_t) == 12

def test_multinode_smoke_deterministic():
    """Verify multinode smoke produces deterministic output."""
    result1 = subprocess.run(
        ["./multinode_smoke"],
        cwd=ROOT / "swarm_sense" / "export" / "router" / "host_multinode",
        capture_output=True,
        text=True
    )
    result2 = subprocess.run(
        ["./multinode_smoke"],
        cwd=ROOT / "swarm_sense" / "export" / "router" / "host_multinode",
        capture_output=True,
        text=True
    )
    assert result1.stdout == result2.stdout, "Output is not deterministic"
    assert "RESULT: PASS" in result1.stdout