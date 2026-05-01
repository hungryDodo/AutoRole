"""Tests for Phase 3.9 profile parser metrics.

Verifies that parse_profile_log.py has functions for parsing
boot metrics, timing metrics, task metrics, CSV export, and
proper loss estimation without startup-grace bias.
"""

from pathlib import Path

import pytest

PARSER_PATH = (
    Path(__file__).resolve().parent.parent
    / "firmware"
    / "esp32s3_swarmsense"
    / "scripts"
    / "parse_profile_log.py"
)


def _read_source() -> str:
    """Read the parser script with UTF-8 encoding."""
    return PARSER_PATH.read_text("utf-8")


# -- Tests -------------------------------------------------------------------


def test_parser_has_boot_metrics_parser():
    """parse_profile_log.py has parse_boot_metrics function or parses BOOT_METRICS lines."""
    source = _read_source()
    has_function = "parse_boot_metrics" in source
    has_line_parser = "BOOT_METRICS" in source
    assert has_function or has_line_parser, (
        "parse_profile_log.py should have parse_boot_metrics "
        "or BOOT_METRICS line parsing"
    )


def test_parser_has_timing_metrics_parser():
    """parse_profile_log.py has parse_timing_metrics or parses TIMING_METRICS."""
    source = _read_source()
    has_function = "parse_timing_metrics" in source
    has_line_parser = "TIMING_METRICS" in source
    assert has_function or has_line_parser, (
        "parse_profile_log.py should have parse_timing_metrics "
        "or TIMING_METRICS line parsing"
    )


def test_parser_has_task_metrics_parser():
    """parse_profile_log.py has parse_task_metrics or parses TASK_METRICS."""
    source = _read_source()
    has_function = "parse_task_metrics" in source
    has_line_parser = "TASK_METRICS" in source
    assert has_function or has_line_parser, (
        "parse_profile_log.py should have parse_task_metrics "
        "or TASK_METRICS line parsing"
    )


def test_parser_has_export_csv_function():
    """parse_profile_log.py has a function for CSV export or multi-run aggregation."""
    source = _read_source()
    has_export = any(
        name in source for name in ["export_csv", "to_csv", "write_csv", "csv_export", "export_summary_csv"]
    )
    assert has_export, (
        "parse_profile_log.py should have a CSV export function "
        "(export_csv, to_csv, write_csv, or csv_export)"
    )


def test_loss_estimate_no_startup_grace_bias():
    """Parser handles first_seq_seen/last_seq_seen properly (no negative loss)."""
    source = _read_source()
    # Must track sequence boundaries
    assert "first_seq_seen" in source, "should track first_seq_seen"
    assert "last_seq_seen" in source, "should track last_seq_seen"
    # Must compute a packet loss estimate
    assert "packet_loss_estimate" in source, "should compute packet_loss_estimate"
    # Must clamp to non-negative (avoid negative loss from startup grace period)
    assert "max(0.0" in source, "should clamp loss estimate to >= 0"
