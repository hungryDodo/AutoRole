"""Tests for Phase 3.7 profile log parser."""
import json
import os
import subprocess
import sys
import pytest

SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense", "scripts"
)
PARSER = os.path.join(SCRIPTS_DIR, "parse_profile_log.py")
FIXTURE_DIR = os.path.join(SCRIPTS_DIR, "test_fixtures")


def test_parser_script_exists():
    assert os.path.isfile(PARSER), f"Parser not found: {PARSER}"


def test_receiver_fixture_exists():
    path = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    assert os.path.isfile(path), f"Fixture not found: {path}"


def test_sender_fixture_exists():
    path = os.path.join(FIXTURE_DIR, "sample_sender.log")
    assert os.path.isfile(path), f"Fixture not found: {path}"


def test_parser_runs_on_fixture():
    """Parser should run without error on sample fixture."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, f"Parser failed: {result.stderr}"


def test_parser_output_is_valid_json():
    """Parser output should be valid JSON."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert isinstance(data, dict)


def test_parser_detects_seq_gaps():
    """Parser should detect seq gaps in fixture data."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert data["seq_gaps"] > 0, "Fixture should have seq gaps"


def test_parser_computes_inter_arrival():
    """Parser should compute inter-arrival stats."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "inter_arrival_ms" in data
    assert "mean" in data["inter_arrival_ms"]
    assert data["inter_arrival_ms"]["mean"] > 0


def test_parser_computes_delta_ms():
    """Parser should compute delta_ms stats."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "delta_ms" in data
    assert "mean" in data["delta_ms"]


def test_parser_with_sender_log():
    """Parser should accept --sender-log without error."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    sender_log = os.path.join(FIXTURE_DIR, "sample_sender.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log, "--sender-log", sender_log],
        capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, f"Parser failed: {result.stderr}"


def test_parser_json_output_file():
    """Parser should write to --out file."""
    import tempfile
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        out_path = f.name
    try:
        result = subprocess.run(
            [sys.executable, PARSER, receiver_log, "--out", out_path],
            capture_output=True, text=True, timeout=10
        )
        assert result.returncode == 0
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
        assert "total_recv" in data
    finally:
        os.unlink(out_path)


def test_parser_outputs_first_seq_seen():
    """Parser should output first_seq_seen field."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "first_seq_seen" in data
    assert data["first_seq_seen"] is not None


def test_parser_outputs_last_seq_seen():
    """Parser should output last_seq_seen field."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "last_seq_seen" in data
    assert data["last_seq_seen"] is not None


def test_parser_outputs_expected_packets():
    """Parser should output expected_packets field."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "expected_packets" in data
    assert data["expected_packets"] > 0


def test_parser_outputs_router_decisions_total():
    """Parser should output router_decisions_total field."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "router_decisions_total" in data
    assert "router_decisions_new_seq" in data


def test_parser_outputs_startup_grace_note():
    """Parser should output startup_grace_note field."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    result = subprocess.run(
        [sys.executable, PARSER, receiver_log],
        capture_output=True, text=True, timeout=10
    )
    data = json.loads(result.stdout)
    assert "startup_grace_note" in data
    assert isinstance(data["startup_grace_note"], str)
