"""Tests for Phase 3.8 profiling statistics sanity checks.

Verifies that the parse_profile_log.py parser outputs sane, accurate metrics
including first_seq_seen, last_seq_seen, expected_packets, improved packet
loss estimation, and the distinction between router_decisions_total and
router_decisions_new_seq.
"""
import json
import os
import subprocess
import sys
import tempfile
import pytest

SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense", "scripts"
)
PARSER = os.path.join(SCRIPTS_DIR, "parse_profile_log.py")
FIXTURE_DIR = os.path.join(SCRIPTS_DIR, "test_fixtures")


def _run_parser(receiver_log, sender_log=None):
    """Run parser on a log file and return parsed JSON dict."""
    cmd = [sys.executable, PARSER, receiver_log]
    if sender_log:
        cmd.extend(["--sender-log", sender_log])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, f"Parser failed: {result.stderr}"
    return json.loads(result.stdout)


def _run_parser_on_text(text, sender_text=None):
    """Run parser on inline log text via temp files."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", delete=False, encoding="utf-8"
    ) as f:
        f.write(text)
        recv_path = f.name
    sender_path = None
    try:
        if sender_text:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".log", delete=False, encoding="utf-8"
            ) as f:
                f.write(sender_text)
                sender_path = f.name
        return _run_parser(recv_path, sender_path)
    finally:
        os.unlink(recv_path)
        if sender_path:
            os.unlink(sender_path)


def test_first_seq_seen_in_output():
    """Parser outputs first_seq_seen matching the first CSV_RECV seq_id."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert "first_seq_seen" in data
    # First CSV_RECV line has seq=1
    assert data["first_seq_seen"] == 1


def test_last_seq_seen_in_output():
    """Parser outputs last_seq_seen matching the last CSV_RECV seq_id."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert "last_seq_seen" in data
    # Last CSV_RECV line has seq=23
    assert data["last_seq_seen"] == 23


def test_expected_packets_calculation():
    """expected_packets = last_seq_seen - first_seq_seen + 1."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert "expected_packets" in data
    # first=1, last=23 => expected = 23 - 1 + 1 = 23
    assert data["expected_packets"] == 23


def test_expected_packets_with_wrap():
    """expected_packets handles 16-bit seq wrap correctly."""
    log_text = (
        "CSV_RECV,65534,0,beep,210,45,950000,950120,120,0.0,32,ok,0\n"
        "CSV_RECV,65535,0,beep,215,50,950100,950225,125,105.0,32,ok,0\n"
        "CSV_RECV,0,0,beep,220,55,950200,950340,140,110.0,32,ok,0\n"
        "CSV_RECV,1,0,beep,225,60,950300,950450,150,105.0,32,ok,0\n"
    )
    data = _run_parser_on_text(log_text)
    assert data["first_seq_seen"] == 65534
    assert data["last_seq_seen"] == 1
    # Wrap: (65536 - 65534) + 1 + 1 = 4
    assert data["expected_packets"] == 4


def test_packet_loss_sanity():
    """packet_loss_estimate is between 0 and 1 (inclusive)."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert 0.0 <= data["packet_loss_estimate"] <= 1.0


def test_packet_loss_with_gaps():
    """packet_loss_estimate reflects actual gaps in sequence."""
    # 5 packets sent (seq 1-5), only 3 received (1, 3, 5)
    log_text = (
        "CSV_RECV,1,0,beep,210,45,950000,950120,120,0.0,32,ok,0\n"
        "CSV_RECV,3,0,beep,215,50,950100,950225,125,200.0,32,ok,0\n"
        "CSV_RECV,5,0,beep,220,55,950200,950340,140,200.0,32,ok,0\n"
    )
    data = _run_parser_on_text(log_text)
    assert data["expected_packets"] == 5
    assert data["total_recv"] == 3
    # loss = 1 - 3/5 = 0.4
    assert abs(data["packet_loss_estimate"] - 0.4) < 0.01


def test_router_decisions_distinction():
    """Parser outputs router_total and router_new_seq separately."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert "router_decisions_total" in data
    assert "router_decisions_new_seq" in data
    # From fixture: router_total=4, router_new_seq=2
    assert data["router_decisions_total"] == 4
    assert data["router_decisions_new_seq"] == 2
    # Backward compat alias
    assert data["router_decisions"] == data["router_decisions_total"]


def test_startup_grace_note_present():
    """Output has startup_grace_note field as a string."""
    receiver_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    data = _run_parser(receiver_log)
    assert "startup_grace_note" in data
    assert isinstance(data["startup_grace_note"], str)
    assert len(data["startup_grace_note"]) > 0


def test_startup_grace_note_mismatch():
    """startup_grace_note explains when total_recv != expected_packets."""
    # 5 expected, only 3 received
    log_text = (
        "CSV_RECV,1,0,beep,210,45,950000,950120,120,0.0,32,ok,0\n"
        "CSV_RECV,3,0,beep,215,50,950100,950225,125,200.0,32,ok,0\n"
        "CSV_RECV,5,0,beep,220,55,950200,950340,140,200.0,32,ok,0\n"
    )
    data = _run_parser_on_text(log_text)
    assert "lost" in data["startup_grace_note"].lower() or \
           "not captured" in data["startup_grace_note"].lower()


def test_backward_compat_old_format():
    """Old CSV_RECEIVER_STATS format (8 fields) still parses correctly."""
    # Old format: CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,
    #              seq_gap_count,router_count,bytes_recv,last_seq,uptime_ms
    log_text = (
        "CSV_RECV,1,0,beep,210,45,950000,950120,120,0.0,32,ok,0\n"
        "CSV_RECV,2,0,beep,215,50,950100,950225,125,105.0,32,ok,0\n"
        "CSV_RECV,3,0,beep,220,55,950200,950340,140,105.0,32,ok,0\n"
        "CSV_RECEIVER_STATS,3,3,0,0,5,96,3,1000\n"
    )
    data = _run_parser_on_text(log_text)
    # router_total and router_new_seq should both be 5 (old format maps both to router_count)
    assert data["router_decisions_total"] == 5
    assert data["router_decisions_new_seq"] == 5
    # Backward compat alias
    assert data["router_decisions"] == 5
    assert data["total_recv"] == 3
    assert data["first_seq_seen"] == 1
    assert data["last_seq_seen"] == 3
    assert data["expected_packets"] == 3


def test_backward_compat_old_format_fixture():
    """Old-format fixture (if present) still parses without error."""
    # Create an old-format log to verify backward compat
    old_log = os.path.join(FIXTURE_DIR, "sample_receiver.log")
    # The current fixture uses new format, so we test old format via inline text
    log_text = (
        "CSV_RECV,10,0,beep,210,45,950000,950120,120,0.0,32,ok,0\n"
        "CSV_RECV,11,0,beep,215,50,950100,950225,125,105.0,32,ok,0\n"
        "CSV_RECEIVER_STATS,2,2,0,0,3,64,11,2000\n"
    )
    data = _run_parser_on_text(log_text)
    assert data["router_decisions_total"] == 3
    assert data["router_decisions_new_seq"] == 3
    assert data["first_seq_seen"] == 10
    assert data["last_seq_seen"] == 11
    assert data["expected_packets"] == 2
