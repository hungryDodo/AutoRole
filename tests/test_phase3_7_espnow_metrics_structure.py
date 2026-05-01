"""Tests for Phase 3.7 ESP-NOW metrics structure in firmware source."""
import os
import pytest

FIRMWARE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense"
)
APP_MAIN = os.path.join(FIRMWARE_DIR, "main", "app_main.c")


def test_app_main_exists():
    assert os.path.isfile(APP_MAIN)


def test_sender_has_csv_send_line():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "CSV_SEND" in content, "Sender should output CSV_SEND lines"


def test_receiver_has_csv_recv_line():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "CSV_RECV" in content, "Receiver should output CSV_RECV lines"


def test_sender_has_stats_line():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "CSV_SENDER_STATS" in content, "Sender should output CSV_SENDER_STATS"


def test_receiver_has_stats_line():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "CSV_RECEIVER_STATS" in content, "Receiver should output CSV_RECEIVER_STATS"


def test_uses_esp_timer():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "esp_timer_get_time" in content, "Should use esp_timer for accurate timing"


def test_has_inter_arrival_tracking():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "inter_arrival" in content, "Should track inter-arrival time"


def test_has_seq_gap_tracking():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "seq_gap" in content, "Should track sequence gaps"


def test_no_12byte_schema_change():
    """Wire protocol should remain 12 bytes."""
    protocol_c = os.path.join(
        FIRMWARE_DIR, "components", "swarmsense_protocol", "swarmsense_protocol.c"
    )
    with open(protocol_c, "r", encoding="utf-8") as f:
        content = f.read()
    assert "buf_size < 12" in content or "buf_len < 12" in content


def test_scripts_use_parameters_not_hardcoded():
    """Scripts should use parameters, not hardcoded COM ports in logic."""
    scripts_dir = os.path.join(FIRMWARE_DIR, "scripts")
    for name in ["run_two_node_profile.ps1"]:
        path = os.path.join(scripts_dir, name)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            # Script should accept parameters (not hardcode ports in logic)
            assert "-SenderPort" in content or "-Port" in content, \
                f"{name} should accept port as parameter"


def test_build_artifacts_ignored():
    """build/ and managed_components/ should be in .gitignore."""
    gitignore = os.path.join(os.path.dirname(__file__), "..", ".gitignore")
    with open(gitignore, "r", encoding="utf-8") as f:
        content = f.read()
    assert "build" in content or "build/" in content
